//! mac (`VICTORY_METAL_RT=1`): Metal acceleration structures built from the title's own
//! builder calls, beside the console's structures (`docs/metal/ray-tracing-roadmap.md`,
//! Stage 1).
//!
//! The D3D12 approach does not carry to Metal: there a structure is bytes in a buffer at a
//! card address, the title's own address for it, and an instance names its bottom level by
//! that address. A Metal structure is an object with no address. So:
//!
//! - **The table** ([`MAP`], without a buffer placement): the
//!   title address a structure is built at (its name on the console) to the Metal structure
//!   built from the same description.
//! - **Bottom levels** are built from the title's vertex and index buffers where they lie:
//!   title memory is wrapped as Metal buffers (`super::memory`), so a geometry is a buffer and
//!   an offset, resolved again when its list is submitted like every title address a stream
//!   names. Geometry transforms are copied at the call into a
//!   layer buffer and given row-major.
//! - **Top levels** are indirect instance structures: each 72-byte record names its bottom
//!   level by resource ID. The title's addresses are not rewritten to host addresses in a
//!   compute pass; the title's descriptions are read at the call (`crate::rt`) and the records
//!   written on the CPU: the transform as it is, the user ID the title's 24-bit instance ID,
//!   the mask its mask, the options its four D3D12 flag bits (the same values in Metal).
//! - **Per top level** a layer buffer holds what a converted shader's structure slot will
//!   point at (Stage 5): the converter's header (the top level's resource ID and the address
//!   of one dword an instance, its `InstanceContributionToHitGroupIndex`), then the count and
//!   the instance records the build reads.
//! - **An instance that names nothing built** (a refused bottom level, an address nothing was
//!   built at, null, a bottom level with no triangle) names a stand-in bottom level with a
//!   mask of 0, so no ray meets it and the instances after it keep their indices (an indirect
//!   instance needs a structure; `Empty` stands in for a whole top level).
//!
//! - **The console's input formats** (the roadmap's Stage 2): a
//!   geometry's packed indices (index format 53) are decoded to 16-bit indices, and its
//!   quantised positions (vertex format 16) to packed float3, by compute passes of the
//!   layer's, recorded on the title's list ahead of the call's builds, into one layer buffer
//!   a call ([`Decoded`]). A pass reads title memory where it lies, as a build does, and the
//!   build then names the layer buffer. The kernels are `DECODE` and `POSITIONS` in
//!   Metal shading language, in the bridge (`K_RT_DECODE`). `VICTORY_METAL_RT_DECODE=0` leaves the
//!   passes out and refuses such geometry by format (`crate::rt`).
//!
//! Lifetimes: a Metal object is released when nothing names it ([`Object`]): the table, the
//! top levels built over it, and the lists whose commands name it. Nothing is freed when the
//! title frees structure memory yet (Stage 3): a structure leaves the table only when its
//! address is built at again or a build there is refused. An update is a full build; a copy
//! shares its source's structure (`crate::rt`).

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::bridge::RtDesc;
use super::stream::{RT_BOTTOM_HEAD, RT_GEOMETRY, RT_POSITIONS_HEAD, RT_REFIT, RtGeometry, RtPass};
use super::{Handle, Metal, Stream};
use crate::rt::{
    C_BOTTOMS, C_CALL_BUILDS, C_CALL_COPIES, C_CALL_PREBUILDS, C_CALL_REHYDRATES, C_COPIES, C_COPY_WITHOUT, C_DECODED, C_EMPTY, C_ENDED,
    C_IN_PLACE, C_INSTANCES, C_MADE, C_NO_LIST, C_NO_MEMORY, C_NULL, C_POSITIONS, C_POSITION_VERTICES, C_PREBUILD_REFUSED, C_REFUSED, C_REHYDRATES, C_TOPS,
    C_TRANSFORMS, C_TRIANGLES, C_UNBUILT, C_UPDATES, Geometry, Job, Refusal, count,
};

/// Bytes of the Metal structures alive, and how many there are.
static BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
/// Bytes of the layer's buffers alive (top levels' headers, contributions and instance
/// records; a call's transforms).
static BUFFER_BYTES: AtomicU64 = AtomicU64::new(0);

/// A Metal acceleration structure: released, once no list may still name it, when the last
/// holder lets go.
pub(crate) struct Object {
    pub(crate) handle: Handle,
    /// Its `gpuResourceID`: what an indirect instance and a shader's header name it by.
    pub(crate) id: u64,
    /// The bytes it was made with.
    pub(crate) size: u64,
    /// The list segment that builds it (or copies into it) has been handed to the GPU's queue.
    submitted: std::sync::atomic::AtomicBool,
}

impl Object {
    fn new(m: &Metal, size: u64) -> Option<Arc<Object>> {
        let made = m.structure(size)?;
        BYTES.fetch_add(size, Ordering::Relaxed);
        LIVE.fetch_add(1, Ordering::Relaxed);
        count(C_MADE, 1);
        Some(Arc::new(Object { handle: made.handle, id: made.resource_id, size, submitted: std::sync::atomic::AtomicBool::new(false) }))
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        BYTES.fetch_sub(self.size, Ordering::Relaxed);
        LIVE.fetch_sub(1, Ordering::Relaxed);
        super::memory::bury(self.handle);
    }
}

/// A shared buffer of the layer's, zeroed: released as an [`Object`] is.
pub(crate) struct Buffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    cpu: usize,
    len: usize,
}

impl Buffer {
    /// At least `len` bytes, in whole steps of 64 KiB: such a buffer comes out of the
    /// library's buffer heaps, so making one a frame adds nothing to the residency set.
    fn new(m: &Metal, len: usize) -> Option<Arc<Buffer>> {
        let len = len.max(1).next_multiple_of(1 << 16);
        let b = m.new_buffer(len)?;
        BUFFER_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        Some(Arc::new(Buffer { handle: b.handle, gpu: b.gpu, cpu: b.cpu, len }))
    }

    /// Writes `bytes` at `at`.
    fn write<T: Copy>(&self, at: usize, values: &[T]) {
        let n = std::mem::size_of_val(values);
        assert!(at + n <= self.len, "a write past a layer buffer's end");
        // SAFETY: inside the buffer's `len` shared bytes, which only its maker writes, before
        // any command that reads them is submitted.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), (self.cpu as *mut u8).add(at), n) };
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        BUFFER_BYTES.fetch_sub(self.len as u64, Ordering::Relaxed);
        super::memory::bury(self.handle);
    }
}

/// `Runs`: free runs of a range of bytes, taken first fit: offset to length, none
/// touching another.
struct Runs(BTreeMap<u64, u64>);

impl Runs {
    /// The first free run of `len` bytes.
    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &free) = self.0.iter().find(|e| *e.1 >= len)?;
        self.0.remove(&at);
        if free > len {
            self.0.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.0.range(..at).next_back()
            && before + l == at
        {
            self.0.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.0.remove(&(at + len)) {
            n += l;
        }
        self.0.insert(from, n);
    }
}

/// The positions' pool (`VICTORY_METAL_RT_POSITIONS_MB=<MiB>`, off unless set; `Pool`
/// and `Range`): one buffer of the layer's in which each bottom level built has a copy of its
/// triangles' positions, for the replacements that read the hit triangle's vertices (a view
/// declared with `positions`: the reflections' trace). A copy: dword 0 the geometries G, dwords 1
/// to G the first triangle of each geometry, dword G + 1 the triangles; from byte 4 (G + 2) 36
/// bytes a triangle, its three vertices' float3 in the order of its indices, after the
/// geometry's transform. The header is written here on the CPU and the triangles by a pass of
/// the bridge's on the title's list ahead of the call's builds (`K_RT_POSITIONS`,
/// `TRIANGLES`). A top level's instance array (a dword an instance: its bottom
/// level's copy's offset, or [`NONE`]) is not in the pool but in the top level's own buffer,
/// written on the CPU with its records; and a build always takes a new range (not written in
/// place where the size is the same), so a list recorded before reads the copy it was bound to.
struct Pool {
    buffer: super::pages::Ours,
    /// The replacements' ray counters (`u252 space1`): a replacement adds to 16 dwords from byte 34000.
    counts: super::pages::Ours,
    size: u64,
    state: Mutex<PoolState>,
}

struct PoolState {
    free: Runs,
    used: u64,
    most: u64,
    copies: u64,
    triangles: u64,
    refused: u64,
}

/// No copy: an instance's dword where its bottom level has none.
const NONE: u32 = u32::MAX;

/// A copy's bytes in the pool, free again when nothing holds it: the bottom level's record, the
/// top levels built over it, and through them the lists that trace them.
pub(crate) struct Range {
    at: u64,
    len: u64,
    triangles: u64,
    /// Its bottom level was built again into the same Metal object since: a top level built
    /// before then still names this copy, and traces the object's new triangles.
    stale: std::sync::atomic::AtomicBool,
}

/// Why a hit may find no copy, counted on the CPU while the pool is on: instances that name a
/// built bottom level; of them with no copy, the bottom level a copy's (named at two
/// addresses), and not; then structure views bound to a built top level, those of them with a
/// copy gone stale among their instances' ([`Range::stale`]), and those stale copies.
static WITHOUT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Copies nothing holds any more, with the frame they were let go in: their bytes are free for
/// another copy only once the GPU has run a frame [`RESTING_FRAMES`] later ([`settle`]), as a Metal
/// object is released ([`super::memory::bury`]): an instance array the GPU still has may name them.
/// `VICTORY_METAL_RT_POOL_REST=0` gives them back at once, as until 8 December.
static RESTING: Mutex<Vec<(u64, u64, u64, u64)>> = Mutex::new(Vec::new());
const RESTING_FRAMES: u64 = 4;

fn rests() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_METAL_RT_POOL_REST").is_ok_and(|v| v.trim() == "0"))
}

fn give_back(p: &Pool, ranges: &[(u64, u64, u64, u64)]) {
    let mut s = p.state.lock().unwrap_or_else(|e| e.into_inner());
    for &(_, at, len, triangles) in ranges {
        s.free.give(at, len);
        s.used -= len;
        s.copies -= 1;
        s.triangles -= triangles;
    }
}

/// The resting copies whose frames have run go back to the free ones (once a present).
fn settle() {
    let Some(p) = pool() else { return };
    let finished = super::memory::finished_frame();
    let done: Vec<(u64, u64, u64, u64)> = {
        let mut resting = RESTING.lock().unwrap_or_else(|e| e.into_inner());
        let (done, wait) = resting.drain(..).partition(|r| r.0 + RESTING_FRAMES <= finished);
        *resting = wait;
        done
    };
    give_back(p, &done);
}

impl Drop for Range {
    fn drop(&mut self) {
        let Some(p) = pool() else { return };
        let it = (crate::frame::current(), self.at, self.len, self.triangles);
        if rests() && !cfg!(test) {
            RESTING.lock().unwrap_or_else(|e| e.into_inner()).push(it);
        } else {
            give_back(p, &[it]);
        }
    }
}

/// The pool's size asked for: `VICTORY_METAL_RT_POSITIONS_MB` (1 to 4095: an offset is a dword),
/// under `VICTORY_METAL_RT=1`; a test's ([`positions_for_test`]).
static POOL_MB: AtomicU64 = AtomicU64::new(u64::MAX);
static POOL: OnceLock<Option<Pool>> = OnceLock::new();

fn pool_mb() -> u64 {
    let mut mb = POOL_MB.load(Ordering::Relaxed);
    if mb == u64::MAX {
        mb = std::env::var("VICTORY_METAL_RT_POSITIONS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|mb| (1..=4095).contains(mb)).unwrap_or(0);
        if !crate::mac_switches::metal_rt() {
            mb = 0;
        }
        POOL_MB.store(mb, Ordering::Relaxed);
    }
    mb
}

fn pool() -> Option<&'static Pool> {
    let mb = pool_mb();
    if mb == 0 {
        return None;
    }
    POOL.get_or_init(|| {
        let size = mb << 20;
        let made = (|| {
            Some(Pool {
                buffer: super::pages::Ours::new(size as usize)?,
                counts: super::pages::Ours::new(1 << 16)?,
                size,
                state: Mutex::new(PoolState { free: Runs(BTreeMap::from([(0, size)])), used: 0, most: 0, copies: 0, triangles: 0, refused: 0 }),
            })
        })();
        match &made {
            Some(_) => tracing::info!("VICTORY_METAL_RT_POSITIONS_MB={mb}: each bottom level built has a copy of its triangles' positions in a pool of {mb} MiB"),
            None => tracing::warn!("VICTORY_METAL_RT_POSITIONS_MB={mb}: the pool could not be made; no positions are copied"),
        }
        made
    })
    .as_ref()
}

/// Whether bottom levels get copies of their triangles' positions: a replacement whose views
/// declare `positions` is taken only then (`crate::shader_replace`).
pub(crate) fn positions_on() -> bool {
    pool().is_some()
}

/// The GPU addresses a replacement that declares positions is given at `u254 space1` (the pool)
/// and `u252 space1` (the ray counters).
pub(crate) fn positions_views() -> Option<(u64, u64)> {
    pool().map(|p| (p.buffer.gpu, p.counts.gpu))
}

/// The pool on for the tests of this process, `mb` MiB (unless it was made already).
#[cfg(test)]
pub(crate) fn positions_for_test(mb: u64) -> bool {
    POOL_MB.store(mb, Ordering::Relaxed);
    pool().is_some()
}

/// The pool's bytes at `at`, for a test that reads a copy.
#[cfg(test)]
pub(crate) fn positions_read(at: u64, dwords: usize) -> Vec<u32> {
    let p = pool().expect("the pool");
    assert!(at + 4 * dwords as u64 <= p.size);
    // SAFETY: inside the pool (checked); the test reads when the GPU is done.
    unsafe { std::slice::from_raw_parts(p.buffer.at.add(at as usize).cast::<u32>(), dwords) }.to_vec()
}

/// A bottom level's copy: its range taken, its header written, and one pass a geometry recorded
/// into `stream`. `None` without room (counted): its instances get
/// [`NONE`], and a replacement takes such a hit as one with no positions.
fn write_copy(pool: &Pool, stream: &mut Stream, p: &Placed, unmapped: Handle) -> Option<Arc<Range>> {
    let geometries = p.words.len() as u64;
    let header = 4 * (geometries + 2);
    let len = (header + 36 * p.triangles).next_multiple_of(16);
    let at = {
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = s.free.take(len) else {
            s.refused += 1;
            return None;
        };
        s.used += len;
        s.most = s.most.max(s.used);
        s.copies += 1;
        s.triangles += p.triangles;
        at
    };
    let range = Arc::new(Range { at, len, triangles: p.triangles, stale: std::sync::atomic::AtomicBool::new(false) });
    let mut head = Vec::with_capacity(geometries as usize + 2);
    head.push(geometries as u32);
    let mut first = 0u64;
    for (i, words) in p.words.iter().enumerate() {
        head.push(first as u32);
        if words[7] > 0 {
            stream.rt_positions((pool.buffer.handle(), at), header, first, p.job.geometries[i].described.vertices, unmapped, words);
            let base = RT_BOTTOM_HEAD + RT_GEOMETRY * i;
            for &(operand, va, bytes) in p.fixes.iter().filter(|f| (base..base + RT_GEOMETRY).contains(&f.0)) {
                let operand = RT_POSITIONS_HEAD + operand - base;
                stream.fix_place(operand, operand + 1, va, bytes);
            }
        }
        first += words[7];
    }
    head.push(first as u32);
    // SAFETY: the range's own first bytes in the pool, which no pass writes (they write from `header` on).
    unsafe { std::ptr::copy_nonoverlapping(head.as_ptr().cast::<u8>(), pool.buffer.at.add(at as usize), 4 * head.len()) };
    Some(range)
}

/// The layer's record of a Metal structure, by its name in [`MAP`].
pub(crate) struct Built {
    pub(crate) object: Arc<Object>,
    pub(crate) top: bool,
    /// A bottom level with no triangle: `object` is the stand-in's, and an instance of it is
    /// masked out.
    empty: bool,
    /// Named at two addresses (a copy's source and destination): a build at either makes a
    /// new object.
    shared: bool,
    /// `MTLAccelerationStructureUsage` it was sized with.
    usage: u64,
    /// A top level: its header, count, contributions and instance records.
    data: Option<Arc<Buffer>>,
    /// A top level: the bottom levels its instances name, alive while it is.
    #[allow(dead_code)]
    holds: Vec<Arc<Object>>,
    /// A top level's instances, a bottom level's triangles.
    #[allow(dead_code)]
    pub(crate) members: u64,
    /// A bottom level: its copy in the positions' pool.
    pub(crate) positions: Option<Arc<Range>>,
    /// A top level: the copies its instance array names, alive while it is.
    #[allow(dead_code)]
    ranges: Vec<Arc<Range>>,
    /// A top level under `VICTORY_METAL_RT_ORDERED`: the buffer of its Metal object, kept through
    /// builds in place, with the header, the contributions and the instance array of as many
    /// instances as the number beside it; each build copies its own into it on the list.
    side: Option<(Arc<Buffer>, usize)>,
    /// A bottom level: its geometries' triangles, index types and vertex formats: a refit takes
    /// the same.
    shape: Vec<[u64; 3]>,
    /// A bottom level built to allow compaction: where its compacted size is written.
    compacted: Option<Arc<SizeSlot>>,
}

/// Where the instance array begins in a top level's own buffer of `capacity` instances
/// ([`Built::side`]): after the header and the contributions, which are where a build's are.
fn side_array_at(capacity: usize) -> usize {
    (CONTRIBUTIONS_AT + 4 * capacity).next_multiple_of(16)
}

impl Range {
    /// The copy's offset in the pool.
    #[cfg(test)]
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Built {
    /// A top level's header for a converted shader's structure slot: the GPU address of 64
    /// bytes, the top level's resource ID and the address of its contributions (one dword an
    /// instance). Stage 5 binds it ([`traced`]).
    pub(crate) fn header(&self) -> Option<u64> {
        match &self.side {
            Some((side, _)) => Some(side.gpu),
            None => self.data.as_ref().filter(|_| self.top).map(|d| d.gpu),
        }
    }

    /// A top level's instance array (`u<248+k> space1`): the GPU address of a dword an instance,
    /// the offset of its bottom level's copy in the positions' pool, or all ones.
    pub(crate) fn array(&self) -> Option<u64> {
        match &self.side {
            Some((side, capacity)) => Some(side.gpu + side_array_at(*capacity) as u64),
            None => self.data.as_ref().filter(|_| self.top).map(|d| d.gpu + array_at(self.members as usize) as u64),
        }
    }
}

/// What a list's commands name, kept until the list has run.
#[allow(dead_code)]
pub(crate) enum Kept {
    /// A structure the list traces, or reads (a copy's source).
    Built(Arc<Built>),
    /// A structure the list builds, refits or copies into.
    Building(Arc<Built>),
    Buffer(Arc<Buffer>),
}

/// The Metal structures by name: the title address the console's structure is built at.
static MAP: RwLock<BTreeMap<u64, Arc<Built>>> = RwLock::new(BTreeMap::new());

fn map() -> std::sync::RwLockWriteGuard<'static, BTreeMap<u64, Arc<Built>>> {
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

fn map_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<u64, Arc<Built>>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// The structure named `at`.
pub(crate) fn structure(at: u64) -> Option<Arc<Built>> {
    map_read().get(&at).cloned()
}

/// The structure named `at` ends: a build there was refused, so what stood there is not what
/// The title has there now.
pub(crate) fn ended(at: u64) {
    if map().remove(&at).is_some() {
        count(C_ENDED, 1);
    }
}

/// The blocks of structure memory the title's allocator made (`crate::bvh::structure_block`):
/// address to bytes.
static BLOCKS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// `VICTORY_METAL_RT_FREE`, since the start: the title's frees seen; structures ended by a free
/// of a range of the title's arena, by a free of a whole block, by a free of an address that is
/// neither, and with streamed memory taken back; frees at which nothing was named.
static FREED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn block(at: u64, size: u64) {
    if at != 0 {
        BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, size);
    }
}

/// The structures named in `[from, to)` end; how many. What they held is let go with no lock of
/// this module held (an object's release and a copy's range take other locks).
fn end_range(from: u64, to: u64) -> u64 {
    let gone: Vec<Arc<Built>> = {
        let mut m = map();
        let names: Vec<u64> = m.range(from..to).map(|(&a, _)| a).collect();
        names.into_iter().filter_map(|a| m.remove(&a)).collect()
    };
    let n = gone.len() as u64;
    count(C_ENDED, n);
    drop(gone);
    n
}

/// `rt::freed`: the title gives the structure memory at `at` back. A range its
/// arena handed out: the structure named there ends. A block of its allocator's: every
/// structure named in it ends (the arena's block has the address of the arena's first range:
/// the arena's size entry tells them apart, 0 for its base when nothing is handed out there).
/// Any other address: the structure named at it ends. The memory is the
/// title's in every case and its own function runs after this.
pub(crate) fn freed(at: u64) {
    if at == 0 {
        return;
    }
    FREED[0].fetch_add(1, Ordering::Relaxed);
    // The title's arena first: its entries take a lock of the title's, none of ours held.
    let handed = if crate::bvh::in_arena(at) { crate::bvh::handed_out(at) } else { 0 };
    let (ended, kind) = if handed != 0 {
        (end_range(at, at + handed), 1)
    } else {
        let block = BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
        match block {
            Some(len) => (end_range(at, at + len.max(1)), 2),
            None => (end_range(at, at + 1), 3),
        }
    };
    FREED[kind].fetch_add(ended, Ordering::Relaxed);
    if ended == 0 {
        FREED[5].fetch_add(1, Ordering::Relaxed);
    }
}

/// `rt::released`: the streaming allocator takes back `[at, at + len)` of its arena
/// (`crate::pager`, a block or a small page's slots): the structures named in it end. On the
/// console a prebuilt (rehydrated) structure is bytes of its resource's memory and goes with
/// it; the title frees none. Called under the pager's locks: this module's are taken one at a
/// time and no pager lock is taken under them.
pub(crate) fn released(at: usize, len: usize) {
    if len == 0 || !crate::mac_switches::metal_rt_free() {
        return;
    }
    let ended = end_range(at as u64, at as u64 + len as u64);
    FREED[4].fetch_add(ended, Ordering::Relaxed);
}

/// The title copied the structure named `source` to `dest`: both name one Metal structure
/// from here on, until either is built at again.
pub(crate) fn copied(list: usize, dest: u64, source: u64, compact: bool) {
    // Stage 3 (`VICTORY_METAL_RT_COPY`): a bottom level's copy is a structure of its own.
    if copy_on()
        && let Some(m) = super::metal()
        && structure(source).is_some_and(|from| !from.top && !from.empty)
    {
        let mut done = false;
        crate::list::metal::structures(list as crate::object::This, |stream| {
            let kept = copy_into(m, stream, dest, source, compact);
            done = !kept.is_empty();
            kept
        });
        if done {
            return;
        }
    }
    let mut m = map();
    let Some(from) = m.get(&source).cloned() else {
        count(C_COPY_WITHOUT, 1);
        if m.remove(&dest).is_some() {
            count(C_ENDED, 1);
        }
        return;
    };
    let shared = || {
        Arc::new(Built {
            object: from.object.clone(),
            top: from.top,
            empty: from.empty,
            shared: true,
            usage: from.usage,
            data: from.data.clone(),
            holds: from.holds.clone(),
            members: from.members,
            positions: from.positions.clone(),
            ranges: from.ranges.clone(),
            side: from.side.clone(),
            shape: from.shape.clone(),
            compacted: from.compacted.clone(),
        })
    };
    if !from.shared {
        m.insert(source, shared());
    }
    if from.top && copy_on() {
        STAGE3[6].fetch_add(1, Ordering::Relaxed);
    }
    m.insert(dest, shared());
    count(C_COPIES, 1);
}

/// `MTLAttributeFormat` of a vertex format the builder takes, by DXGI number: the float,
/// half and normalised formats of two, three and four components Metal's builder accepts.
/// Format 16 is the console's quantised position, never given to Metal as it is.
fn attribute(format: u32) -> Option<u64> {
    Some(match format {
        6 => 30,  // R32G32B32_FLOAT: Float3
        24 => 41, // R10G10B10A2_UNORM: UInt1010102Normalized
        10 => 27, // R16G16B16A16_FLOAT: Half4
        34 => 25, // R16G16_FLOAT: Half2
        13 => 24, // R16G16B16A16_SNORM: Short4Normalized
        37 => 22, // R16G16_SNORM: Short2Normalized
        11 => 21, // R16G16B16A16_UNORM: UShort4Normalized
        35 => 19, // R16G16_UNORM: UShort2Normalized
        28 => 9,  // R8G8B8A8_UNORM: UChar4Normalized
        31 => 12, // R8G8B8A8_SNORM: Char4Normalized
        49 => 7,  // R8G8_UNORM: UChar2Normalized
        51 => 10, // R8G8_SNORM: Char2Normalized
        _ => return None,
    })
}

/// `MTLAttributeFormatFloat3`.
const FLOAT3: u64 = 30;

/// `MTLAccelerationStructureUsagePreferFastBuild` (2), for D3D12's `PREFER_FAST_BUILD` (8), and
/// under `VICTORY_METAL_RT_REFIT` `MTLAccelerationStructureUsageRefit` (1) for a bottom level's
/// `ALLOW_UPDATE` (1).
fn usage(flags: u32, top: bool) -> u64 {
    (if flags & 8 != 0 { 2 } else { 0 }) | u64::from(!top && flags & 1 != 0 && refit_on())
}

thread_local! {
    /// Stage 3's switches as a test sets them for its own thread (bit 0 refit, 1 copy, 2 compact).
    static TEST_SWITCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn switches_for_test(bits: u64) {
    TEST_SWITCHES.with(|s| s.set(bits));
}

/// Stage 3's counts, for a test ([`STAGE3`]).
#[cfg(test)]
pub(crate) fn stage3() -> [u64; 7] {
    std::array::from_fn(|i| STAGE3[i].load(Ordering::Relaxed))
}

/// The structures named in a range end, for a test, as a free ends them.
#[cfg(test)]
pub(crate) fn end_for_test(from: u64, to: u64) -> u64 {
    end_range(from, to)
}

fn test_switch(bit: u64) -> bool {
    cfg!(test) && TEST_SWITCHES.with(|s| s.get()) & bit != 0
}

pub(crate) fn refit_on() -> bool {
    test_switch(1) || crate::mac_switches::metal_rt_refit()
}

fn copy_on() -> bool {
    test_switch(2) || crate::mac_switches::metal_rt_copy()
}

fn compact_on() -> bool {
    test_switch(4) || crate::mac_switches::metal_rt_compact()
}

/// Stage 3, since the start: refits; updates asked where no refit could be (built in full);
/// copies made as structures of their own, and of them compacted; compacting copies made as
/// clones because the compacted size was not there yet; the bytes compaction saved; copies of
/// top levels (shared as before).
static STAGE3: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The compacted sizes (`VICTORY_METAL_RT_COMPACT`): a buffer of the layer's, a dword a bottom
/// level built to allow compaction, written by the library after the build
/// ([`Stream::rt_size`]) and read here when the title asks the compacting copy. 0: not written yet.
struct Sizes {
    buffer: super::pages::Ours,
    free: Mutex<Runs>,
}

const SIZES_BYTES: u64 = 1 << 20;

fn sizes() -> Option<&'static Sizes> {
    static MADE: OnceLock<Option<Sizes>> = OnceLock::new();
    MADE.get_or_init(|| Some(Sizes { buffer: super::pages::Ours::new(SIZES_BYTES as usize)?, free: Mutex::new(Runs(BTreeMap::from([(0, SIZES_BYTES)]))) }))
        .as_ref()
}

/// A dword of [`Sizes`], free again when its structure's record goes (its build has run by then:
/// the list that built it kept the record).
pub(crate) struct SizeSlot(u64);

impl SizeSlot {
    fn take() -> Option<Arc<SizeSlot>> {
        let s = sizes()?;
        let at = s.free.lock().unwrap_or_else(|e| e.into_inner()).take(4)?;
        // SAFETY: the slot's own dword; no build writes it until this one's is recorded.
        unsafe { s.buffer.at.add(at as usize).cast::<u32>().write_volatile(0) };
        Some(Arc::new(SizeSlot(at)))
    }

    /// The size the library wrote, 0 before it did.
    fn read(&self) -> u64 {
        // SAFETY: the slot's own dword, which the GPU writes once.
        sizes().map_or(0, |s| u64::from(unsafe { s.buffer.at.add(self.0 as usize).cast::<u32>().read_volatile() }))
    }
}

impl Drop for SizeSlot {
    fn drop(&mut self) {
        if let Some(s) = sizes() {
            s.free.lock().unwrap_or_else(|e| e.into_inner()).give(self.0, 4);
        }
    }
}

/// Stage 3: the bottom level named `source` is copied into a Metal structure
/// of its own, named `dest`, by a command recorded into `stream`: compacted when `compact` and
/// its compacted size has been written (and is smaller), else a clone of the same size. The
/// copy has the source's triangles, so it shares the source's copy in the positions' pool.
/// What the command names, or nothing where no copy was recorded (the caller shares).
pub(crate) fn copy_into(m: &Metal, stream: &mut Stream, dest: u64, source: u64, compact: bool) -> Vec<Kept> {
    let Some(from) = structure(source).filter(|from| !from.top && !from.empty) else { return Vec::new() };
    if dest == source {
        return Vec::new();
    }
    let size = from.compacted.as_ref().map_or(0, |s| s.read());
    let compacting = compact && compact_on() && size > 0 && size < from.object.size;
    if compact && compact_on() && !compacting {
        STAGE3[4].fetch_add(1, Ordering::Relaxed);
    }
    let Some(object) = Object::new(m, if compacting { size.next_multiple_of(16) } else { from.object.size }) else {
        count(C_NO_MEMORY, 1);
        return Vec::new();
    };
    stream.rt_copy(object.handle, from.object.handle, compacting);
    STAGE3[2].fetch_add(1, Ordering::Relaxed);
    if compacting {
        STAGE3[3].fetch_add(1, Ordering::Relaxed);
        STAGE3[5].fetch_add(from.object.size - object.size, Ordering::Relaxed);
    }
    let built = Arc::new(Built {
        object,
        top: false,
        empty: false,
        shared: false,
        // A compacted structure is not refitted: its next update is a full build.
        usage: if compacting { from.usage & !1 } else { from.usage },
        data: None,
        holds: Vec::new(),
        members: from.members,
        positions: from.positions.clone(),
        ranges: Vec::new(),
        side: None,
        shape: from.shape.clone(),
        compacted: None,
    });
    map().insert(dest, built.clone());
    count(C_COPIES, 1);
    vec![Kept::Building(built), Kept::Built(from)]
}

/// The stand-in bottom level (one triangle with all its corners at the origin, which no ray
/// meets) and its zeroed vertices, which a geometry with no triangle also names.
struct StandIn {
    object: Arc<Object>,
    vertices: Arc<Buffer>,
}

/// Made at the first build, in a submission of its own so that it is built before any top
/// level that names it.
fn stand_in(m: &Metal) -> Option<&'static StandIn> {
    static MADE: OnceLock<Option<StandIn>> = OnceLock::new();
    MADE.get_or_init(|| {
        let vertices = Buffer::new(m, 48)?;
        let words: RtGeometry = [vertices.handle, 0, 12, FLOAT3, 0, 0, 0, 1, 1, 0, 0, 36, 0];
        let mut desc = [RtDesc { top: 0, count: 1, geometries: words.as_ptr() as u64, ..Default::default() }];
        if !m.structure_sizes(&mut desc) || desc[0].size == 0 {
            tracing::warn!("metal rt: this device has no ray tracing; no Metal structure is built");
            return None;
        }
        let object = Object::new(m, desc[0].size)?;
        let mut s = Stream::default();
        s.build_bottom(object.handle, 0, desc[0].scratch, 0, &[words]);
        if let Err(at) = m.submit(&mut s) {
            tracing::warn!(at, "metal rt: the stand-in bottom level's build was refused; no Metal structure is built");
            return None;
        }
        object.submitted.store(true, Ordering::Relaxed);
        Some(StandIn { object, vertices })
    })
    .as_ref()
}

/// `decoded_indices`: the bytes the indices' pass writes for `triangles`
/// triangles, on 256 bytes: 12 a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// The bytes of a call's decoded inputs that `g` takes ([`Decoded`]).
fn decoded_bytes(g: &Geometry) -> u64 {
    let triangles = g.triangles();
    if triangles == 0 {
        return 0;
    }
    let indices = if g.described.index_format == 53 { decoded_indices(triangles) } else { 0 };
    let positions = if g.described.vertex_format == 16 { decoded_positions(g.described.vertices) } else { 0 };
    indices + positions
}

/// The bytes the positions' pass writes for `vertices` vertices, on 256 bytes: 12 a vertex
/// (the step of the decode buffer).
fn decoded_positions(vertices: u32) -> u64 {
    (u64::from(vertices) * 12).next_multiple_of(256)
}

/// One decode pass of a call: from title memory at `va` (`len` bytes; `source` is where that
/// is now, resolved again at submission) to `out` bytes into the call's buffer.
struct Pass {
    pass: RtPass,
    source: (Handle, u64),
    va: u64,
    len: u64,
    out: u64,
    count: u32,
    argument: u32,
    most: u32,
}

/// A call's decoded inputs (one buffer for the call): the layer buffer the passes
/// write and the builds read, the bytes of it taken, and the passes in the builds' order.
/// The list keeps the buffer until it has run ([`Kept`]); it is then released as every layer
/// buffer is, once no submission may still name it.
struct Decoded {
    buffer: Arc<Buffer>,
    at: u64,
    passes: Vec<Pass>,
}

/// `VICTORY_METAL_RT_CHECK=1`: what the check found, since the start: geometries read,
/// plain index buffers with an index at or past the vertex count, packed buffers with one
/// (their triangles are made 0 0 0 by the pass), packed buffers with a triangle whose block
/// is past the block records or whose indices lie past the sized bytes, packed buffers asked
/// for more triangles than they hold, quantised headers with a number that is not finite,
/// index buffers that could not be read.
static CHECKED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Reads `g`'s inputs on the CPU as the build and the passes will read them on the GPU, and
/// counts and says (the first twenty of a kind) what lies out of bounds.
fn check(dest: u64, index: usize, g: &Geometry) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let d = &g.described;
    let triangles = g.triangles();
    if triangles == 0 {
        return;
    }
    CHECKED[0].fetch_add(1, Ordering::Relaxed);
    let say = |kind: usize, what: String| {
        CHECKED[kind].fetch_add(1, Ordering::Relaxed);
        if SAID.fetch_add(1, Ordering::Relaxed) < 60 {
            tracing::warn!(
                "metal rt check: structure {dest:#x} geometry {index}: {what} (index format {}, vertex format {}, {} indices, {} vertices, stride {}, ib {:#x}, vb {:#x})",
                d.index_format, d.vertex_format, d.indices, d.vertices, d.stride, d.ib, d.vb
            );
        }
    };
    let mut bytes = vec![0u8; g.index_len as usize];
    if d.index_format != 0 && !crate::host::read_into(d.ib as *const u8, &mut bytes) {
        say(6, format!("its {} index bytes cannot be read", g.index_len));
        return;
    }
    let dword = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    match d.index_format {
        57 | 42 => {
            let size = if d.index_format == 57 { 2 } else { 4 };
            let most = bytes.chunks_exact(size).take(3 * triangles as usize).map(|b| if size == 2 { u32::from(u16::from_le_bytes([b[0], b[1]])) } else { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }).max().unwrap_or(0);
            if most >= d.vertices {
                say(1, format!("a plain index of {most}"));
            }
        }
        53 => {
            let (blocks, words) = (dword(0).unwrap_or(0) & 0x1_FFFF, dword(4).unwrap_or(0));
            let first = 12 + 16 * blocks as usize;
            let indices = first + 4 * words as usize;
            if triangles > words {
                say(4, format!("{triangles} triangles asked of a packed buffer of {words}"));
            }
            let (mut past, mut over) = (0u32, 0u32);
            for t in 0..triangles.min(words) as usize {
                let Some(tri) = dword(first + 4 * t) else {
                    past += 1;
                    continue;
                };
                let block = tri >> 21;
                let record = 12 + 16 * block as usize;
                let (Some(r0), Some(r1)) = (dword(record), dword(record + 4)) else {
                    past += 1;
                    continue;
                };
                if block >= blocks {
                    past += 1;
                }
                let base = ((((r0 >> 14) & 1) << 16) | (r1 & 0xFFFF)) as usize;
                for c in [tri & 0x7F, (tri >> 7) & 0x7F, (tri >> 14) & 0x7F] {
                    let at = indices + 2 * (base + c as usize);
                    match bytes.get(at..at + 2) {
                        Some(b) if u32::from(u16::from_le_bytes([b[0], b[1]])) >= d.vertices => over += 1,
                        Some(_) => {}
                        None => past += 1,
                    }
                }
            }
            if past > 0 {
                say(3, format!("{past} reads of a packed buffer past its {blocks} block records or its {} sized bytes ({words} triangle dwords)", g.index_len));
            }
            if over > 0 {
                say(2, format!("{over} packed indices at or past the vertex count"));
            }
        }
        _ => {}
    }
    if d.vertex_format == 16
        && let Some(header) = crate::rt::read::<[u32; 8]>(d.vb.wrapping_sub(crate::rt::HEADER))
        && [0, 1, 2, 4, 5, 6].iter().any(|i| !f32::from_bits(header[*i]).is_finite())
    {
        say(5, format!("a quantised header with a number that is not finite: {:?} mode {}", [0, 1, 2, 4, 5, 6].map(|i| f32::from_bits(header[i])), header[3]));
    }
}

/// One geometry as the library builds it, and the title addresses in it to resolve again at
/// submission: (the operand of the buffer among the geometry's eleven, the address, the
/// bytes). A geometry with no triangle keeps its place in the list (its index is its place)
/// over the stand-in's vertices. Refused: a buffer no wrap holds whole, a place Metal's
/// builder does not take (it asks a vertex offset and a stride on 4 bytes whatever the
/// format, and an index offset on the index's size: found with the validation layer on this
/// Mac; the header's "a multiple of the vertex stride" is not what it checks). Packed indices
/// and quantised positions each get a pass in `decoded` and the geometry names its output:
/// 16-bit indices, float3 positions 12 bytes apart, in the call's buffer. The packed buffer and the
/// positions' header must lie on 4 bytes.
fn place(
    g: &Geometry,
    zeros: &Buffer,
    transform: Option<(Handle, u64)>,
    mut decoded: Option<&mut Decoded>,
) -> Result<(RtGeometry, Vec<(usize, u64, u64)>), Refusal> {
    let d = &g.described;
    let opaque = u64::from(d.flags & 1 != 0);
    let triangles = g.triangles();
    if triangles == 0 {
        return Ok(([zeros.handle, 0, 12, FLOAT3, 0, 0, 0, 0, opaque, 0, 0, 0, 0], Vec::new()));
    }
    let held = |at: u64, len: u64| -> Result<super::memory::Place, Refusal> {
        super::memory::translate(at, len).filter(|p| p.left as u64 >= len).ok_or(Refusal::NoCopy)
    };
    let mut fixes = Vec::new();
    // (buffer, offset, stride, format, the bytes the build reads)
    let vertices = if d.vertex_format == 16 {
        let out = decoded.as_deref_mut().ok_or(Refusal::Quantised)?;
        // The header before the vertex buffer is read with the vertices, from the same wrap.
        let header = d.vb.checked_sub(crate::rt::HEADER).ok_or(Refusal::Header)?;
        let len = crate::rt::HEADER + g.vertex_len;
        let source = held(header, len)?;
        if source.offset % 4 != 0 || d.stride % 4 != 0 {
            return Err(Refusal::Alignment);
        }
        let at = out.at;
        out.at += decoded_positions(d.vertices);
        out.passes.push(Pass { pass: RtPass::Positions, source: (source.handle, source.offset), va: header, len, out: at, count: d.vertices, argument: d.stride as u32, most: 0 });
        (out.buffer.handle, at, 12, FLOAT3, 12 * u64::from(d.vertices))
    } else {
        let format = attribute(d.vertex_format).ok_or(Refusal::VertexFormat)?;
        let vertices = held(d.vb, g.vertex_len)?;
        if vertices.offset % 4 != 0 || d.stride % 4 != 0 {
            return Err(Refusal::Alignment);
        }
        fixes.push((0, d.vb, g.vertex_len));
        (vertices.handle, vertices.offset, d.stride, format, g.vertex_len)
    };
    let (index, index_at, kind, index_bytes) = match d.index_format {
        0 => (0, 0, 0, 0),
        53 => {
            let out = decoded.as_deref_mut().ok_or(Refusal::Packed)?;
            let packed = held(d.ib, g.index_len)?;
            if packed.offset % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            let at = out.at;
            out.at += decoded_indices(triangles);
            // An index names one of the geometry's vertices: the pass keeps no other.
            out.passes.push(Pass { pass: RtPass::Indices, source: (packed.handle, packed.offset), va: d.ib, len: g.index_len, out: at, count: triangles, argument: u32::from(d.swap), most: d.vertices });
            (out.buffer.handle, at, 1, 6 * u64::from(triangles))
        }
        f => {
            let size = if f == 57 { 2 } else { 4 };
            let indices = held(d.ib, g.index_len)?;
            if indices.offset % size != 0 {
                return Err(Refusal::Alignment);
            }
            fixes.push((4, d.ib, g.index_len));
            (indices.handle, indices.offset, size / 2, g.index_len)
        }
    };
    let (matrix, matrix_at) = transform.unwrap_or((0, 0));
    Ok((
        [vertices.0, vertices.1, vertices.2, vertices.3, index, index_at, kind, u64::from(triangles), opaque, matrix, matrix_at, vertices.4, index_bytes],
        fixes,
    ))
}

/// The title's call is recorded on `list`: each job becomes a Metal build where the call
/// stands in the list. `rehydrate`: the jobs are a rehydrate call's.
/// `asks` (`VICTORY_METAL_RT=only`): the title's asks for a compacted size, (the structure's name,
/// The title address of the qword to answer).
pub(crate) fn record(list: usize, jobs: Vec<Job>, rehydrate: bool, asks: Vec<(u64, u64)>) {
    if jobs.is_empty() && asks.is_empty() {
        return;
    }
    let Some(m) = super::metal() else { return };
    let mut jobs = Some(jobs);
    let mut written = Vec::new();
    let done = crate::list::metal::structures(list as crate::object::This, |stream| {
        let mut kept = record_jobs(m, stream, jobs.take().unwrap_or_default(), rehydrate);
        kept.extend(answer(stream, &asks, &mut written));
        kept
    });
    if !done {
        count(C_NO_LIST, 1);
    }
    // The answers the GPU writes into title memory, told to the list as its other writes there are.
    for at in written {
        crate::list::metal::title_written(list as crate::object::This, at, 4);
    }
}

/// `VICTORY_METAL_RT=only`, since the start: asks for a compacted size answered by the GPU from
/// the structure built; answered on the CPU with 0 (nothing was built at the name, or it has no
/// triangle, or the answer's memory is not wrapped); asks of another type, not answered.
static ASKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn ask_of_another_type(kind: u32) {
    if ASKS[2].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(kind, "metal rt: the title asks for post-build information of a type other than the compacted size; not answered");
    }
}

/// Answers the title's asks for a compacted size. The
/// qword is set to 0 on the CPU now; for a structure this call built, its compacted size (which
/// the library writes into the layer's sizes buffer once the build has run, [`Stream::rt_size`])
/// is then copied over its low dword on the list: the sizes first, then the copies, after the
/// call's builds. What the commands name, and the title addresses the GPU writes into `written`.
fn answer(stream: &mut Stream, asks: &[(u64, u64)], written: &mut Vec<u64>) -> Vec<Kept> {
    let mut kept = Vec::new();
    let Some(sizes) = sizes().filter(|_| !asks.is_empty()) else { return kept };
    let mut copies = Vec::new();
    for &(name, ask) in asks {
        // SAFETY: the title's qword for the answer, checked readable; the title's own thread is in the call.
        if crate::rt::read::<u64>(ask).is_none() {
            ASKS[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        unsafe { (ask as *mut u64).write_unaligned(0) };
        let built = structure(name).filter(|b| !b.top && !b.empty);
        let place = super::memory::translate(ask, 4).filter(|p| p.left >= 4);
        // `VICTORY_METAL_RT_ASK_PERCENT=<n>` (a diagnostic): the answer is n hundredths of the Metal structure's
        // size as built, written now, and not its compacted size: how the title's streaming follows the answer.
        static PERCENT: OnceLock<u64> = OnceLock::new();
        let percent = *PERCENT.get_or_init(|| std::env::var("VICTORY_METAL_RT_ASK_PERCENT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
        if let (Some(built), true) = (&built, percent > 0) {
            // SAFETY: as above.
            unsafe { (ask as *mut u64).write_unaligned((built.object.size * percent / 100).next_multiple_of(256)) };
            ASKS[0].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        match (built, place) {
            (Some(built), Some(place)) if built.compacted.is_some() => {
                let slot = built.compacted.as_ref().map_or(0, |s| s.0);
                copies.push((slot, place, ask));
                ASKS[0].fetch_add(1, Ordering::Relaxed);
                kept.push(Kept::Built(built));
            }
            _ => {
                ASKS[1].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    for (slot, place, ask) in copies {
        stream.copy((sizes.buffer.handle(), slot), (place.handle, place.offset), 4);
        stream.fix_place(2, 3, ask, 4);
        written.push(ask);
    }
    kept
}

/// Metal's sizes (the structure, its build's scratch, a refit's scratch) of a structure
/// described without its buffers, for a prebuild (`crate::rt::prebuild`): a bottom level of
/// `described` geometries as [`place`] would give them to the build (the console's formats as
/// decoded), or a top level of `count` instances. `None` without the device or its ray tracing.
pub(crate) fn prebuild_sizes(top: bool, flags: u32, count: u32, described: &[crate::rt::Described]) -> Option<[u64; 3]> {
    let m = super::metal()?;
    let words: Vec<RtGeometry> = described
        .iter()
        .map(|d| {
            let triangles = if d.vertices == 0 || d.vb == 0 {
                0
            } else if d.index_format == 0 {
                d.vertices / 3
            } else {
                d.indices / 3
            };
            let (stride, format) = if d.vertex_format == 16 { (12, FLOAT3) } else { (d.stride, attribute(d.vertex_format).unwrap_or(FLOAT3)) };
            let kind = match d.index_format {
                0 => 0,
                42 => 2,
                _ => 1,
            };
            [0, 0, stride, format, 0, 0, kind, u64::from(triangles), u64::from(d.flags & 1 != 0), 0, 0, 0, 0]
        })
        .collect();
    if !top && words.iter().all(|w| w[7] == 0) {
        // No triangle: the stand-in is named in its place; the title is told a small structure.
        return Some([256, 256, 256]);
    }
    let mut desc = [RtDesc {
        top: u64::from(top),
        count: if top { u64::from(count.max(1)) } else { words.len() as u64 },
        geometries: words.as_ptr() as u64,
        usage: usage(flags, top),
        ..Default::default()
    }];
    (m.structure_sizes(&mut desc) && desc[0].size > 0).then(|| [desc[0].size, desc[0].scratch, desc[0].refit_scratch])
}

/// A job placed: its geometries' words and their fix-ups, its triangles.
struct Placed {
    job: Job,
    words: Vec<RtGeometry>,
    fixes: Vec<(usize, u64, u64)>,
    triangles: u64,
}

/// Records `jobs` into `stream` in their order, and maps what they build. Returns what the
/// commands name. Inside `memory::collecting`, the title memory the builds read is pinned
/// with the stream.
pub(crate) fn record_jobs(m: &Metal, stream: &mut Stream, jobs: Vec<Job>, rehydrate: bool) -> Vec<Kept> {
    let mut kept = Vec::new();
    // Title memory that is no longer mapped when the list is submitted resolves to this
    // buffer (`memory::resolve`); the library builds a geometry that names it with no
    // triangle and reads a decode pass's source there as zeros.
    let unmapped = super::pages::scratch().map_or(0, |(handle, _)| handle);
    let refuse_all = |jobs: &[Job]| {
        count(C_NO_MEMORY, jobs.len() as u64);
        for j in jobs {
            ended(j.dest);
        }
    };
    let Some(stand) = stand_in(m) else {
        refuse_all(&jobs);
        return kept;
    };
    // The transforms of the call, 48 bytes each, in one buffer.
    let transforms = jobs.iter().flat_map(|j| &j.geometries).filter(|g| g.transform.is_some() && g.triangles() > 0).count();
    let matrices = if transforms > 0 {
        let Some(b) = Buffer::new(m, 48 * transforms) else {
            refuse_all(&jobs);
            return kept;
        };
        count(C_TRANSFORMS, transforms as u64);
        kept.push(Kept::Buffer(b.clone()));
        Some(b)
    } else {
        None
    };
    // Decoded indices ([`decoded_indices`]) and positions (12 bytes a vertex): one buffer for
    // the call. Without
    // one, the structures that need it get none.
    let decoded_len: u64 = jobs.iter().flat_map(|j| &j.geometries).map(decoded_bytes).sum();
    let mut jobs = jobs;
    let mut decoded = if decoded_len > 0 {
        match Buffer::new(m, decoded_len as usize) {
            Some(buffer) => Some(Decoded { buffer, at: 0, passes: Vec::new() }),
            None => {
                jobs.retain(|j| {
                    let needs = j.geometries.iter().any(|g| decoded_bytes(g) > 0);
                    if needs {
                        count(C_NO_MEMORY, 1);
                        ended(j.dest);
                    }
                    !needs
                });
                None
            }
        }
    } else {
        None
    };
    let mut matrix = 0usize;
    let mut placed = Vec::with_capacity(jobs.len());
    for job in jobs {
        let mut p = Placed { job, words: Vec::new(), fixes: Vec::new(), triangles: 0 };
        let mut refused = None;
        let passes = decoded.as_ref().map_or(0, |d| d.passes.len());
        for (i, g) in p.job.geometries.iter().enumerate() {
            let transform = match (&matrices, &g.transform) {
                (Some(b), Some((_, bytes))) if g.triangles() > 0 => {
                    b.write(48 * matrix, bytes);
                    matrix += 1;
                    Some((b.handle, 48 * (matrix as u64 - 1)))
                }
                _ => None,
            };
            if crate::mac_switches::metal_rt_check() {
                check(p.job.dest, i, g);
            }
            match place(g, &stand.vertices, transform, decoded.as_mut()) {
                Ok((words, fixes)) => {
                    p.triangles += words[7];
                    p.words.push(words);
                    // The operand of the geometry's first word in the command.
                    p.fixes.extend(fixes.into_iter().map(|(operand, at, len)| (RT_BOTTOM_HEAD + RT_GEOMETRY * i + operand, at, len)));
                }
                Err(r) => {
                    refused = Some(r);
                    break;
                }
            }
        }
        match refused {
            Some(r) => {
                r.count();
                ended(p.job.dest);
                // A refused structure's passes are not run.
                if let Some(d) = decoded.as_mut() {
                    d.passes.truncate(passes);
                }
            }
            None => placed.push(p),
        }
    }
    // The device's sizes, one call for the call's structures. A bottom level with no triangle
    // is not built: the stand-in is named in its place.
    let mut descs: Vec<RtDesc> = placed
        .iter()
        .filter(|p| p.job.top || p.triangles > 0)
        .map(|p| RtDesc {
            top: u64::from(p.job.top),
            count: if p.job.top { p.job.instances.len().max(1) as u64 } else { p.words.len() as u64 },
            geometries: p.words.as_ptr() as u64,
            usage: usage(p.job.flags, p.job.top),
            ..Default::default()
        })
        .collect();
    if !descs.is_empty() && !m.structure_sizes(&mut descs) {
        refuse_all(&placed.into_iter().map(|p| p.job).collect::<Vec<_>>());
        return kept;
    }
    // The passes go on the list ahead of the call's builds: the bridge runs them in a compute
    // encoder that ends before the builds' encoder begins, and each encoder waits for the one
    // before it, so a build reads what its pass wrote in the same submission.
    // The call's index passes first, then its position passes: one change of
    // pipeline a call.
    if let Some(mut d) = decoded {
        d.passes.sort_by_key(|p| p.pass as u8);
        for p in &d.passes {
            stream.rt_decode(p.pass, p.source, (d.buffer.handle, p.out), p.count, p.argument, p.most, unmapped);
            stream.fix_place(1, 2, p.va, p.len);
            match p.pass {
                RtPass::Indices => count(C_DECODED, 1),
                RtPass::Positions => {
                    count(C_POSITIONS, 1);
                    count(C_POSITION_VERTICES, u64::from(p.count));
                }
            }
        }
        kept.push(Kept::Buffer(d.buffer));
    }
    // The copies of the bottom levels' positions, after the decode passes whose output they read.
    let pool = pool();
    let copies: Vec<Option<Arc<Range>>> = placed
        .iter()
        .map(|p| match pool {
            Some(pool) if !p.job.top && p.triangles > 0 => write_copy(pool, stream, p, unmapped),
            _ => None,
        })
        .collect();
    let mut sized = descs.into_iter();
    for (p, copy) in placed.into_iter().zip(copies) {
        let Placed { job, words, fixes, triangles } = p;
        if !job.top && triangles == 0 {
            count(C_EMPTY, 1);
            let built = Arc::new(Built {
                object: stand.object.clone(),
                top: false,
                empty: true,
                shared: false,
                usage: 0,
                data: None,
                holds: Vec::new(),
                members: 0,
                positions: None,
                ranges: Vec::new(),
                side: None,
                shape: Vec::new(),
                compacted: None,
            });
            map().insert(job.dest, built);
            continue;
        }
        let Some(desc) = sized.next() else { break };
        // Into the object that stands at the address when it is this level's and large
        // enough, as the console builds in place; else a new one, and the old one goes when
        // nothing names it.
        let ordered = job.top && crate::mac_switches::metal_rt_ordered();
        let standing = structure(job.dest)
            .filter(|s| s.top == job.top && !s.empty && !s.shared && s.usage == desc.usage && s.object.size >= desc.size)
            .filter(|s| !ordered || s.side.as_ref().is_some_and(|(_, capacity)| *capacity >= job.instances.len()));
        let mut side = standing.as_ref().and_then(|s| s.side.clone()).filter(|_| ordered);
        // Stage 3: an update where the structure stands, built to be refitted, of the same geometries.
        let shape: Vec<[u64; 3]> = if job.top { Vec::new() } else { words.iter().map(|w| [w[7], w[6], w[3]]).collect() };
        let refit = job.flags & 0x20 != 0 && standing.as_ref().is_some_and(|s| s.usage & 1 != 0 && s.shape == shape);
        if job.flags & 0x20 != 0 {
            if refit {
                STAGE3[0].fetch_add(1, Ordering::Relaxed);
            } else {
                STAGE3[1].fetch_add(1, Ordering::Relaxed);
                count(C_UPDATES, 1);
            }
        }
        let standing_slot = standing.as_ref().and_then(|s| s.compacted.clone());
        let object = match standing {
            Some(s) => {
                count(C_IN_PLACE, 1);
                if let Some(r) = &s.positions {
                    r.stale.store(true, Ordering::Relaxed);
                }
                s.object.clone()
            }
            None => match (desc.size > 0).then(|| Object::new(m, desc.size)).flatten() {
                Some(o) => o,
                None => {
                    count(C_NO_MEMORY, 1);
                    ended(job.dest);
                    continue;
                }
            },
        };
        let built = if job.top {
            let Some((data, holds, view, ranges)) = instances(m, &job, &object, stand) else {
                count(C_NO_MEMORY, 1);
                ended(job.dest);
                continue;
            };
            let n = job.instances.len() as u64;
            if ordered && side.is_none() {
                // The object's own buffer: the header once, here; the rest by each build's copies.
                let capacity = (n as usize).max(1).next_multiple_of(64);
                let Some(made) = Buffer::new(m, side_array_at(capacity) + 4 * capacity) else {
                    count(C_NO_MEMORY, 1);
                    ended(job.dest);
                    continue;
                };
                made.write(0, &[object.id, made.gpu + CONTRIBUTIONS_AT as u64]);
                side = Some((made, capacity));
            }
            if let Some((side, capacity)) = side.as_ref().filter(|_| n > 0) {
                stream.copy((data.handle, CONTRIBUTIONS_AT as u64), (side.handle, CONTRIBUTIONS_AT as u64), 4 * n);
                stream.copy((data.handle, array_at(n as usize) as u64), (side.handle, side_array_at(*capacity) as u64), 4 * n);
            }
            stream.build_top(object.handle, desc.usage, desc.scratch, (data.handle, records_at(n as usize) as u64), (data.handle, COUNT_AT as u64), n.max(1));
            count(C_TOPS, 1);
            let built = Arc::new(Built { object, top: true, empty: false, shared: false, usage: desc.usage, data: Some(data), holds, members: n, positions: None, ranges, side, shape: Vec::new(), compacted: None });
            if let Some(view) = view.filter(|_| crate::mac_switches::metal_rt_view()) {
                stream.rt_view(built.object.handle, None, VIEW_SIZE, view);
            }
            built
        } else {
            if refit {
                stream.build_bottom(object.handle, desc.usage | RT_REFIT, desc.refit_scratch.max(256), unmapped, &words);
            } else {
                stream.build_bottom(object.handle, desc.usage, desc.scratch, unmapped, &words);
            }
            for (operand, at, len) in fixes {
                stream.fix_place(operand, operand + 1, at, len);
            }
            // Stage 3: a full build that allows compaction (D3D12's flag 2) has its compacted size written.
            // (`VICTORY_METAL_RT=only`: every full build, as the title may ask the size of any.)
            let compacted = if !refit && ((job.flags & 2 != 0 && compact_on()) || crate::mac_switches::metal_rt_only()) { SizeSlot::take() } else { None };
            if let (Some(slot), Some(sizes)) = (&compacted, sizes()) {
                stream.rt_size(object.handle, (sizes.buffer.handle(), slot.0));
            }
            // (a refit keeps the size its build wrote)
            let compacted = compacted.or_else(|| standing_slot.clone().filter(|_| refit));
            count(C_BOTTOMS, 1);
            count(C_TRIANGLES, triangles);
            Arc::new(Built { object, top: false, empty: false, shared: false, usage: desc.usage, data: None, holds: Vec::new(), members: triangles, positions: copy, ranges: Vec::new(), side: None, shape, compacted })
        };
        if rehydrate {
            count(C_REHYDRATES, 1);
        }
        kept.push(Kept::Building(built.clone()));
        map().insert(job.dest, built);
    }
    kept
}

/// A top level's buffer: the converter's header at 0 (64 bytes: the structure's resource ID,
/// the GPU address of the contributions), the instance count at [`COUNT_AT`], the
/// contributions at [`CONTRIBUTIONS_AT`] (a dword an instance), then the 72-byte records.
const COUNT_AT: usize = 64;
const CONTRIBUTIONS_AT: usize = 128;

/// Where the records of a top level of `n` instances begin: on 64 bytes, which Metal's
/// validation layer asks of an instance descriptor buffer's offset (found with it in the game;
/// they were on 16 until Stage 3).
fn records_at(n: usize) -> usize {
    (CONTRIBUTIONS_AT + 4 * n).next_multiple_of(64)
}

/// Where the instance array of a top level of `n` instances begins, after its records.
fn array_at(n: usize) -> usize {
    (records_at(n) + 72 * n.max(1)).next_multiple_of(16)
}

/// Metal's `MTLIndirectAccelerationStructureInstanceDescriptor`: a 3x4 transform (row-major
/// here, as D3D12 has it), options, mask, intersection function table offset, user ID, the
/// bottom level's resource ID.
#[repr(C)]
#[derive(Clone, Copy)]
struct Record {
    transform: [u32; 12],
    options: u32,
    mask: u32,
    table: u32,
    user: u32,
    bottom: u64,
}
const _: () = assert!(size_of::<Record>() == 72);

/// The buffer of the top level `job` describes, built into `top`: the header, the count, the
/// contributions and the records, each instance's bottom level looked up in the table as it
/// stands now (the bottom levels of the same call are in it already: a call's structures are
/// recorded in its order). With it the bottom levels named, and the view of the instances
/// that name one, if this is the top level the view shows.
#[allow(clippy::type_complexity)]
fn instances(m: &Metal, job: &Job, top: &Object, stand: &StandIn) -> Option<(Arc<Buffer>, Vec<Arc<Object>>, Option<[f32; 6]>, Vec<Arc<Range>>)> {
    let n = job.instances.len();
    let records = records_at(n);
    let data = Buffer::new(m, array_at(n) + 4 * n.max(1))?;
    let mut array = Vec::with_capacity(n);
    let mut ranges: Vec<Arc<Range>> = Vec::new();
    data.write(0, &[top.id, data.gpu + CONTRIBUTIONS_AT as u64]);
    data.write(COUNT_AT, &[n as u32]);
    let mut contributions = Vec::with_capacity(n);
    let mut written = Vec::with_capacity(n);
    let mut holds: Vec<Arc<Object>> = vec![stand.object.clone()];
    let mut held: HashSet<Handle> = HashSet::new();
    let mut positions = Vec::new();
    let (mut unbuilt, mut null) = (0u64, 0u64);
    {
        let map = map_read();
        for d in &job.instances {
            let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
            let mut copy = NONE;
            let named = match bottom {
                0 => {
                    null += 1;
                    None
                }
                at => match map.get(&at) {
                    Some(b) if !b.top && !b.empty => {
                        WITHOUT[0].fetch_add(1, Ordering::Relaxed);
                        if b.positions.is_none() {
                            WITHOUT[if b.shared { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(r) = &b.positions {
                            copy = r.at as u32;
                            if !held.contains(&b.object.handle) {
                                ranges.push(r.clone());
                            }
                        }
                        Some(&b.object)
                    }
                    Some(b) if !b.top => None,
                    _ => {
                        unbuilt += 1;
                        None
                    }
                },
            };
            let (id, mask) = match named {
                Some(object) => {
                    if held.insert(object.handle) {
                        holds.push(object.clone());
                    }
                    positions.push([f32::from_bits(d[3]), f32::from_bits(d[7]), f32::from_bits(d[11])]);
                    (object.id, d[12] >> 24)
                }
                None => (stand.object.id, 0),
            };
            let mut transform = [0u32; 12];
            transform.copy_from_slice(&d[..12]);
            written.push(Record { transform, options: (d[13] >> 24) & 0xF, mask, table: 0, user: d[12] & 0x00FF_FFFF, bottom: id });
            contributions.push(d[13] & 0x00FF_FFFF);
            array.push(copy);
        }
    }
    data.write(CONTRIBUTIONS_AT, &contributions);
    data.write(records, &written);
    data.write(array_at(n), &array);
    seen_top(job.dest, n as u64, positions.len() as u64, &positions);
    // The view shows the scene's top level: the title builds several a frame (in the night
    // scene five: two of the scene, of 2,887 and 851 instances, one whose 70 instances are
    // all of packed geometry, and last two of one instance each), so the newest is not it.
    // The one with the most instances that name a built bottom level, as of the last line.
    let most = VIEW_MOST.load(Ordering::Relaxed);
    let shown = positions.len() as u64 * 10 >= most * 9;
    let view = if shown { view_of(&mut positions) } else { None };
    count(C_INSTANCES, n as u64);
    count(C_UNBUILT, unbuilt);
    count(C_NULL, null);
    Some((data, holds, view, ranges))
}

/// The top levels built since the counters' last line, by name: builds, the instances of the
/// newest build and those of them with a built bottom level, and the box of their positions.
type Seen = (u64, u64, u64, [f32; 3], [f32; 3]);

/// The most instances with a built bottom level that one top level had, among those built
/// before the counters' last line: the view's top level has nine tenths of it or more.
static VIEW_MOST: AtomicU64 = AtomicU64::new(0);
static TOPS: Mutex<BTreeMap<u64, Seen>> = Mutex::new(BTreeMap::new());

fn seen_top(at: u64, instances: u64, named: u64, positions: &[[f32; 3]]) {
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in positions.iter().filter(|p| p.iter().all(|c| c.is_finite())) {
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let mut tops = TOPS.lock().unwrap_or_else(|e| e.into_inner());
    let builds = tops.get(&at).map_or(0, |t| t.0) + 1;
    tops.insert(at, (builds, instances, named, low, high));
}

/// The view's texture, in texels.
const VIEW_SIZE: [u32; 2] = [384, 384];

/// Half the side of the square the view shows, in the title's units (metres):
/// `VICTORY_METAL_RT_VIEW_SPAN`, 150 unless set.
fn view_span() -> f32 {
    static SPAN: OnceLock<f32> = OnceLock::new();
    *SPAN.get_or_init(|| {
        std::env::var("VICTORY_METAL_RT_VIEW_SPAN").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|s| *s > 0.0).unwrap_or(150.0)
    })
}

/// The map of a top level whose instances with a built bottom level stand at `positions`
/// (their transforms' translations): centred on the median instance in x and y (the title's
/// structures hold what is streamed around the player, and VIctory does not know the title's
/// view matrix), rays from above the highest instance, the brightness over the heights from
/// a little under the 5th hundredth of the instances to well over the 95th.
fn view_of(positions: &mut Vec<[f32; 3]>) -> Option<[f32; 6]> {
    positions.retain(|p| p.iter().all(|c| c.is_finite()));
    if positions.is_empty() {
        return None;
    }
    let n = positions.len();
    let mut nth = |axis: usize, k: usize| -> f32 {
        let k = k.min(n - 1);
        positions.select_nth_unstable_by(k, |a, b| a[axis].total_cmp(&b[axis]));
        positions[k][axis]
    };
    let (x, y) = (nth(0, n / 2), nth(1, n / 2));
    let (low, high, most) = (nth(2, n / 20), nth(2, n - 1 - n / 20), nth(2, n - 1));
    Some([x, y, view_span(), most + 1000.0, low - 5.0, high + 60.0])
}

/// A top level with no instance, for a structure view that names nothing built: its header's buffer, as a built top level's, with a count of 0.
struct Empty {
    #[allow(dead_code)]
    object: Arc<Object>,
    data: Arc<Buffer>,
}

/// Made at the first trace through a view that names nothing, in a submission of its own.
fn empty(m: &Metal) -> Option<&'static Empty> {
    static MADE: OnceLock<Option<Empty>> = OnceLock::new();
    MADE.get_or_init(|| {
        let stand = stand_in(m)?;
        let mut desc = [RtDesc { top: 1, count: 1, ..Default::default() }];
        if !m.structure_sizes(&mut desc) || desc[0].size == 0 {
            return None;
        }
        let object = Object::new(m, desc[0].size)?;
        let records = records_at(1);
        let data = Buffer::new(m, array_at(1) + 4)?;
        data.write(array_at(1), &[NONE]);
        data.write(0, &[object.id, data.gpu + CONTRIBUTIONS_AT as u64]);
        // The count stays 0; the one record names the stand-in, masked out.
        data.write(records, &[Record { transform: [0; 12], options: 0, mask: 0, table: 0, user: 0, bottom: stand.object.id }]);
        let mut s = Stream::default();
        s.build_top(object.handle, 0, desc[0].scratch, (data.handle, records as u64), (data.handle, COUNT_AT as u64), 1);
        if let Err(at) = m.submit(&mut s) {
            tracing::warn!(at, "metal rt: the empty top level's build was refused");
            return None;
        }
        object.submitted.store(true, Ordering::Relaxed);
        Some(Empty { object, data })
    })
    .as_ref()
}

/// Structures used ahead of their build, by the order the lists reach the GPU's queue: segments
/// handed over; top levels built in them one of whose bottom levels' builds had not been handed
/// over (and such bottom levels); structures traced or copied from whose own build had not.
static AHEAD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A list's segment is handed to the GPU's queue with what its commands name (`kept`): its
/// builds count as on the GPU from here, and what it uses that is not is counted. A record
/// names an object when it is recorded, so a list recorded later and submitted earlier could
/// name an object nothing has built yet (counted 0 in every run of 8 December).
pub(crate) fn handed_over(kept: &[Kept]) {
    if kept.is_empty() {
        return;
    }
    AHEAD[0].fetch_add(1, Ordering::Relaxed);
    for k in kept {
        if let Kept::Building(b) = k {
            b.object.submitted.store(true, Ordering::Relaxed);
        }
    }
    for k in kept {
        match k {
            Kept::Building(b) if b.top => {
                let unbuilt = b.holds.iter().filter(|o| !o.submitted.load(Ordering::Relaxed)).count() as u64;
                if unbuilt > 0 {
                    AHEAD[1].fetch_add(1, Ordering::Relaxed);
                    AHEAD[2].fetch_add(unbuilt, Ordering::Relaxed);
                }
            }
            Kept::Built(b) if !b.object.submitted.load(Ordering::Relaxed) => {
                AHEAD[3].fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

/// `VICTORY_METAL_RT=only`: dispatches dropped because their program still walks the console's
/// structures, and the programs they were of.
static WALKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A dispatch of program `hash`, which walks and has no replacement taken, is dropped: counted,
/// and the program said once.
pub(crate) fn walk_dropped(hash: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    WALKS[0].fetch_add(1, Ordering::Relaxed);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        WALKS[1].fetch_add(1, Ordering::Relaxed);
        tracing::warn!(hash, "metal rt: only: a program that walks the console's structures has no replacement taken (VICTORY_SHADER_REPLACE); its dispatches are dropped");
    }
}

/// Structure views bound for a replacement's query since the start: to the top level built at
/// the address the view names, and to the empty one (no view, or nothing built there).
static TRACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Stage 5: the GPU address a replacement's structure slot
/// `t248+k space1` is given for the title's structure view that names `title`: the header of
/// the Metal top level built there, with what the list must keep while its dispatch may run;
/// the empty top level's where the view names nothing or nothing is built there. `None` on a
/// device with no ray tracing: the dispatch is dropped.
pub(crate) fn traced(title: Option<u64>, k: u8) -> Option<(u64, u64, Option<Kept>)> {
    // `VICTORY_METAL_RT_TRACE_EMPTY` (a diagnostic): `1`: every structure slot gets the empty top level, so every
    // query misses; `k0` to `k3`: only slot `t248+k` does. Against a run without it, this shows whether a
    // replacement's rays hit anything, and through which of its views.
    static ALWAYS_EMPTY: OnceLock<u8> = OnceLock::new();
    let always_empty = *ALWAYS_EMPTY.get_or_init(|| {
        let mask = match std::env::var("VICTORY_METAL_RT_TRACE_EMPTY").ok().as_deref().map(str::trim) {
            Some("1") => 0xF,
            Some(v) => v.strip_prefix('k').and_then(|k| k.parse::<u8>().ok()).filter(|k| *k < 4).map_or(0, |k| 1 << k),
            None => 0,
        };
        if mask != 0 {
            tracing::warn!("VICTORY_METAL_RT_TRACE_EMPTY: replacements' queries through structure slots of mask {mask:#x} trace an empty top level; their rays miss");
        }
        mask
    });
    if always_empty & (1 << (k & 3)) == 0
        && let Some(built) = title.and_then(structure).filter(|b| b.top)
        && let Some(header) = built.header()
    {
        TRACED[0].fetch_add(1, Ordering::Relaxed);
        if !built.ranges.is_empty() {
            let stale = built.ranges.iter().filter(|r| r.stale.load(Ordering::Relaxed)).count() as u64;
            WITHOUT[3].fetch_add(1, Ordering::Relaxed);
            WITHOUT[4].fetch_add(u64::from(stale > 0), Ordering::Relaxed);
            WITHOUT[5].fetch_add(stale, Ordering::Relaxed);
        }
        let array = built.array().unwrap_or(header);
        return Some((header, array, Some(Kept::Built(built))));
    }
    let e = empty(super::metal()?)?;
    TRACED[1].fetch_add(1, Ordering::Relaxed);
    // (its instance array is not read: it has no instance and so no hit)
    Some((e.data.gpu, e.data.gpu + array_at(1) as u64, None))
}

/// The counters' line, once a second while the hooks are in place (called at each present).
pub(crate) fn tick() {
    if !crate::bvh::hooked() {
        return;
    }
    settle();
    static LAST: Mutex<Option<(Instant, Vec<u64>)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let c = crate::rt::counts();
    let Some((at, before)) = last.as_ref() else {
        *last = Some((now, c.to_vec()));
        return;
    };
    if now.duration_since(*at) < Duration::from_secs(1) {
        return;
    }
    let d = |i: usize| c[i] - before[i];
    let by_why = |base: usize| -> String {
        let named: Vec<String> = Refusal::ALL.iter().enumerate().filter(|(i, _)| c[base + i] > 0).map(|(i, r)| format!("{} {}", r.name(), c[base + i])).collect();
        if named.is_empty() { "none".to_owned() } else { named.join(", ") }
    };
    tracing::info!(
        "metal rt: builds: bottom {} (+{}), top {} (+{}); of them updates built in full {}, of rehydrates {}, into the object standing {}; \
         refused: {}; instances {} (+{}): {} name no built bottom level (+{}), {} name none; \
         decoded: {} index buffers, {} geometries' positions ({} vertices); \
         {} structures hold {:.1} MiB ({} bytes), their buffers {:.1} MiB; {} triangles, {} bottom levels with none, {} transforms; \
         copies shared {} ({} with no source); ended {}; objects made {}; no list {}, no memory {}; \
         calls: prebuild {}, build {}, rehydrate {}, copy {}; prebuilds a build would refuse: {}",
        c[C_BOTTOMS],
        d(C_BOTTOMS),
        c[C_TOPS],
        d(C_TOPS),
        c[C_UPDATES],
        c[C_REHYDRATES],
        c[C_IN_PLACE],
        by_why(C_REFUSED),
        c[C_INSTANCES],
        d(C_INSTANCES),
        c[C_UNBUILT],
        d(C_UNBUILT),
        c[C_NULL],
        c[C_DECODED],
        c[C_POSITIONS],
        c[C_POSITION_VERTICES],
        LIVE.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed) as f64 / f64::from(1u32 << 20),
        BYTES.load(Ordering::Relaxed),
        BUFFER_BYTES.load(Ordering::Relaxed) as f64 / f64::from(1u32 << 20),
        c[C_TRIANGLES],
        c[C_EMPTY],
        c[C_TRANSFORMS],
        c[C_COPIES],
        c[C_COPY_WITHOUT],
        c[C_ENDED],
        c[C_MADE],
        c[C_NO_LIST],
        c[C_NO_MEMORY],
        c[C_CALL_PREBUILDS],
        c[C_CALL_BUILDS],
        c[C_CALL_REHYDRATES],
        c[C_CALL_COPIES],
        by_why(C_PREBUILD_REFUSED),
    );
    *last = Some((now, c.to_vec()));
    if crate::mac_switches::metal_rt_check() {
        let k: [u64; 7] = std::array::from_fn(|i| CHECKED[i].load(Ordering::Relaxed));
        tracing::info!(
            "metal rt check: {} geometries read; a plain index past the vertices {}; packed: an index past the vertices {}, a read past the buffer {}, \
             more triangles asked than held {}; a quantised header not finite {}; indices unreadable {}",
            k[0], k[1], k[2], k[3], k[4], k[5], k[6]
        );
    }
    if crate::mac_switches::metal_rt_free() {
        let f: [u64; 6] = std::array::from_fn(|i| FREED[i].load(Ordering::Relaxed));
        tracing::info!(
            "metal rt: frees (VICTORY_METAL_RT_FREE): the title's frees {}; structures ended by a free of an arena range {}, of a block {}, of another address {}, with streamed memory taken back {}; frees that named nothing {}; in the table now {}",
            f[0], f[1], f[2], f[3], f[4], f[5], map_read().len()
        );
    }
    let pre: [u64; 3] = std::array::from_fn(|i| crate::rt::PREBUILT[i].load(Ordering::Relaxed));
    if crate::mac_switches::metal_rt_only() {
        let a: [u64; 3] = std::array::from_fn(|i| ASKS[i].load(Ordering::Relaxed));
        let w: [u64; 2] = std::array::from_fn(|i| WALKS[i].load(Ordering::Relaxed));
        tracing::info!(
            "metal rt: only: prebuilds answered with Metal's sizes, {:.1} MiB of results told since the start; compacted sizes asked: {} answered from the structure, {} with 0, {} of another type; \
             the title's failed structure allocations {}; dispatches of programs that still walk the console's structures, dropped: {} (of {} programs)",
            pre[1] as f64 / f64::from(1u32 << 20), a[0], a[1], a[2],
            crate::bvh::alloc_failures().map_or_else(|| "not known".to_owned(), |n| n.to_string()), w[0], w[1]
        );
    }
    if pre[2] > 0 {
        tracing::info!(
            "metal rt: prebuild sizes (VICTORY_METAL_RT_SIZES): {} prebuilds; the console builder told {:.1} MiB of results, Metal would tell {:.1} MiB; the title's failed structure allocations {}",
            pre[2], pre[0] as f64 / f64::from(1u32 << 20), pre[1] as f64 / f64::from(1u32 << 20),
            crate::bvh::alloc_failures().map_or_else(|| "not known".to_owned(), |n| n.to_string())
        );
    }
    let ra = crate::bvh::rehydrate_answers();
    tracing::info!("metal rt: rehydrate calls {}, of them not answered with success by the console builder {} (the last such answer {:#x})", ra[0], ra[1], ra[2]);
    let ahead: [u64; 4] = std::array::from_fn(|i| AHEAD[i].load(Ordering::Relaxed));
    tracing::info!(
        "metal rt: order: {} segments with structures handed to the queue; top levels built ahead of a bottom level's build {} ({} such bottom levels); structures traced or copied from ahead of their own build {}",
        ahead[0], ahead[1], ahead[2], ahead[3]
    );
    let s3: [u64; 7] = std::array::from_fn(|i| STAGE3[i].load(Ordering::Relaxed));
    if s3.iter().any(|&n| n != 0) || refit_on() || copy_on() {
        tracing::info!(
            "metal rt: stage 3: refits {}, updates built in full where no refit could be {}; copies as structures of their own {}, of them compacted {} \
             ({:.1} MiB saved), compacting copies cloned for want of the size {}; top levels' copies shared {}",
            s3[0], s3[1], s3[2], s3[3], s3[5] as f64 / f64::from(1u32 << 20), s3[4], s3[6]
        );
    }
    if let Some(p) = pool() {
        let s = p.state.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!(
            "metal rt: positions' pool: {} copies of {} triangles in {:.1} MiB of {} (the most {:.1}); {} copies refused for room",
            s.copies, s.triangles, s.used as f64 / f64::from(1u32 << 20), p.size >> 20, s.most as f64 / f64::from(1u32 << 20), s.refused
        );
        let w: [u64; 6] = std::array::from_fn(|i| WITHOUT[i].load(Ordering::Relaxed));
        tracing::info!(
            "metal rt: positions' copies by instance: {} instances named a built bottom level; of them with no copy {} of a copied structure and {} others;              {} structure views bound to a top level with copies, {} of them with a copy whose bottom level was built again in place since ({} such copies)",
            w[0], w[1], w[2], w[3], w[4], w[5]
        );
        // The ray counters, as a replacement adds to them (16 dwords from byte 34000): per position block lanes at
        // its position test, lanes with positions, normals of length 0; then lanes at the facing test and passing it.
        // SAFETY: inside the counters' 64 KiB; the GPU adds to them while this reads, for a log.
        let c: [u32; 14] = std::array::from_fn(|i| unsafe { p.counts.at.add(34000 + 4 * i).cast::<u32>().read_volatile() });
        if c.iter().any(|&n| n != 0) {
            tracing::info!(
                "metal rt: positions read by replacements since the start (wrapping): blocks' lanes at the position test / with positions / normals of length 0: {}/{}/{}, {}/{}/{}, {}/{}/{}, {}/{}/{}; lanes at the facing test {}, passing it {}",
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13]
            );
        }
    }
    let traced = [TRACED[0].load(Ordering::Relaxed), TRACED[1].load(Ordering::Relaxed)];
    if traced != [0, 0] {
        tracing::info!(
            "metal rt: structure views bound for replacements' queries: {} to the top level built at the view's address, {} to the empty one",
            traced[0], traced[1]
        );
    }
    let tops = std::mem::take(&mut *TOPS.lock().unwrap_or_else(|e| e.into_inner()));
    VIEW_MOST.store(tops.values().map(|t| t.2).max().unwrap_or(0), Ordering::Relaxed);
    let text: Vec<String> = tops
        .iter()
        .map(|(at, (builds, n, named, low, high))| {
            format!("{at:#x}: {builds} builds, {n} instances, {named} with a bottom level, from ({:.0}, {:.0}, {:.0}) to ({:.0}, {:.0}, {:.0})", low[0], low[1], low[2], high[0], high[1], high[2])
        })
        .collect();
    tracing::info!("metal rt: top levels built since the last line ({}): {}", tops.len(), text.join("; "));
}

/// Bytes of the Metal structures alive, how many there are, and the bytes of their buffers.
#[cfg(test)]
pub(crate) fn held() -> (u64, u64, u64) {
    (BYTES.load(Ordering::Relaxed), LIVE.load(Ordering::Relaxed), BUFFER_BYTES.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_top_levels_records_start_on_64_bytes_after_its_contributions() {
        assert_eq!(records_at(0), 128);
        assert_eq!(records_at(1), 192);
        assert_eq!(records_at(16), 192);
        assert_eq!(records_at(17), 256);
        assert_eq!(std::mem::offset_of!(Record, user), 60);
        assert_eq!(std::mem::offset_of!(Record, bottom), 64);
    }

    #[test]
    fn every_vertex_format_stage_1_builds_has_a_metal_format_of_its_size() {
        // (DXGI number, MTLAttributeFormat, the bytes Metal reads of a vertex)
        let formats = [(6, 30, 12), (24, 41, 4), (10, 27, 8), (34, 25, 4), (13, 24, 8), (37, 22, 4), (11, 21, 8), (35, 19, 4), (28, 9, 4), (31, 12, 4), (49, 7, 2), (51, 10, 2)];
        for (dxgi, metal, bytes) in formats {
            assert_eq!(attribute(dxgi), Some(metal), "format {dxgi}");
            assert_eq!(crate::rt::vertex_bytes(dxgi), bytes, "format {dxgi}");
        }
        // The console's quantised position has none, nor has a format the builder refuses.
        assert_eq!(attribute(16), None);
        assert_eq!(attribute(41), None);
    }

    #[test]
    fn the_view_is_centred_on_the_median_instance_and_starts_above_the_highest() {
        let mut p: Vec<[f32; 3]> = (0..101).map(|i| [i as f32, 1000.0 - i as f32, 0.1 * i as f32]).collect();
        p.push([f32::NAN, 0.0, 0.0]);
        // One far instance does not move the centre.
        p.push([1.0e6, -1.0e6, 500.0]);
        let v = view_of(&mut p).expect("a view");
        assert!((v[0] - 51.0).abs() <= 1.0 && (v[1] - 949.0).abs() <= 1.0, "{v:?}");
        assert_eq!(v[3], 1500.0);
        assert!(v[4] < 1.0 && v[5] > 60.0 && v[5] < 80.0, "{v:?}");
        assert!(view_of(&mut Vec::new()).is_none());
    }

    #[test]
    fn fast_build_is_the_one_d3d12_flag_that_changes_a_metal_build() {
        assert_eq!(usage(0, true), 0);
        assert_eq!(usage(8, true), 2);
        assert_eq!(usage(1 | 2 | 4 | 16, true), 0);
        assert_eq!(usage(1 | 8, false), 2, "a refit is asked for only under its switch");
    }
}
