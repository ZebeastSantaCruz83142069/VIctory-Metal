//! mac: title textures as Metal textures (`VICTORY_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded. With
//! `VICTORY_METAL_FULL_TEXTURE_CHECK=1` the untracked fallback compares
//! all bytes of each subresource it can upload. Its polling budget is shared
//! with the sampled fallback. `VICTORY_METAL_RETRY_TEXTURE_STAGING=1`
//! requeues subresources missed by a transient staging allocation failure.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

mod eviction_sweep;

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// mac (`VICTORY_MIPS_ON_CARD`): a mip handle's texture ([`for_handle`]),
    /// fed by the handles' uploads alone.
    pub(crate) card: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<victory_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// The upload stream ([`UPLOAD_EPOCH`]) that last took an upload of it ([`upload_unqueued`]).
    taken: AtomicU64,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// The bytes from `memory` the tracker is for ([`tracked_bytes`]).
    tracked_len: std::sync::atomic::AtomicUsize,
    /// mac (`VICTORY_FINAL_RANGES`): the generation of the final
    /// range its bytes were last taken from (0: none; `crate::finals`).
    final_gen: AtomicU64,
    /// An upload was tried. Staging allocation failures can be retried with
    /// `VICTORY_METAL_RETRY_TEXTURE_STAGING`; layout failures wait for a write.
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// A demand that must bypass the once-per-frame check. A new SRV can
    /// expose a finer mip while an earlier upload is still being prepared.
    /// Also set for reactivated untracked textures and staging retries.
    needs_mip_upload: AtomicBool,
    /// Present in `UNTRIED`. Changed only while holding its mutex.
    upload_queued: AtomicBool,
    /// Diagnostics ([`mip_census`]): the whole levels the LOD clamp of the
    /// last shader view of the title's kept out (`ResourceMinLODClamp`,
    /// rounded down; `u8::MAX` before any view), and the least any did.
    last_clamp: AtomicU8,
    least_clamp: AtomicU8,
    /// Diagnostics ([`mip_census`]): the description words of the last shader
    /// view of the title's.
    last_view: [AtomicU32; 10],
    /// Diagnostics ([`mip_census`]): views of the title's made on it, by their
    /// first level (0, 1, 2, 3 or coarser), then views with no description
    /// (all of it).
    views_made: [AtomicU32; 5],
    /// Heap slots that show it now, by their view's first level (0, 1, 2, 3
    /// or coarser): for [`refit`] and the census.
    slot_levels: [AtomicU32; 4],
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Finest mip levels the title has that this texture leaves out
    /// (`VICTORY_METAL_TEX_MIP_DROP`, memory on small Macs): level `n` of the
    /// title is level `n - drop` here. `width`, `height` and `mips` stay the
    /// title's.
    pub(crate) drop: u32,
    /// `VICTORY_METAL_TEX_MIP_DROP`'s part of `drop` ([`mip_drop`]); the rest
    /// is [`view_drop`]'s.
    floor: u32,
    /// `VICTORY_METAL_TEX_VIEW_LEVELS`: the frame a view first asked for a
    /// finer level than it has (`u64::MAX`: none has), for [`refit`].
    finer_since: AtomicU64,
    /// `VICTORY_METAL_TEX_VIEW_LEVELS`: the texture of the same memory with
    /// other levels that is to take this one's place ([`resize`]), and on it,
    /// the frame it was first found uploaded (`u64::MAX`: not yet).
    next: Mutex<Option<Arc<MetalTexture>>>,
    ready_since: AtomicU64,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Out of `TEXTURES` (evicted, let go of or made again): an entry kept
    /// of a view of it (`crate::descriptor::metal`'s view caches) is not
    /// used again.
    evicted: AtomicBool,
    /// mac (`VICTORY_METAL_TARGET_EVICT`): a target whose last resource the
    /// title released while its frame reset ran ([`frame_reset_begins`]);
    /// a look-up takes the mark off again.
    reset_orphan: AtomicBool,
    /// mac (`VICTORY_METAL_ALIAS_SHARE`): the alias pool's heap it is
    /// placed in, held so that the heap lives as long as the texture, and
    /// which placement of the pool its place is of (`super::poolheap`);
    /// `None`: memory of its own.
    pool: Option<(Arc<super::poolheap::PoolHeap>, u64)>,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
    /// `VICTORY_METAL_COPY_SUBS`: subresources a copy wrote on the GPU since
    /// the title last wrote their memory. `hashes` holds their memory as it
    /// was at the copy: they are uploaded again only once that changes.
    gpu_subs: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
static TEXTURES: RwLock<Option<HashMap<(MemoryKey, u64), Arc<MetalTexture>>>> = RwLock::new(None);
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<HashMap<usize, Vec<(MemoryKey, u64)>>>> = Mutex::new(None);

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let mut evicted = Vec::new();
    {
        // Match insertion and eviction's lock order. The table and index must
        // change together so a replacement cannot be removed or unindexed.
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(keys) = by.as_mut().and_then(|m| m.remove(&(memory as usize))) else {
            return;
        };
        let mut kept = Vec::new();
        if let Some(m) = map.as_mut() {
            let resetting = in_frame_reset();
            for k in keys {
                if let Some(t) = m.get(&k).filter(|t| t.target) {
                    if resetting {
                        t.reset_orphan.store(true, Ordering::Relaxed);
                    }
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    evicted.push(t);
                }
            }
        }
        if !kept.is_empty() {
            by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
        }
    }
    drop(evicted);
}

/// `VICTORY_METAL_EVICT=off|<total MB>[,<min age frames>[,<unused MB>]]` (unset: 3072,30,256, as before; 9 Dec):
/// the limits [`evict_unused`] keeps. Once the textures no heap slot names pass `unused` (or all of them pass
/// `total`), it evicts the cold ones (unused `min age` frames) down to a quarter of `unused`: with 256 MB, as before,
/// a texture out of view for 30 frames (3 s at 10 fps) was dropped and made again from the title's memory when it
/// came back into view, a level or the whole texture missing for its first frames (pop-in, a surface black for a
/// frame). A walk keeps 7 GB live and 3-6 GB unused (playtest t4: with 12288,600 and the old 256 MB, 9752 evicted in
/// 300 frames and 708 of them made again). `unused` left out with a total given: half the total. `off` keeps them for
/// the run (the title freeing the memory still drops them, [`forget_at`]).
fn evict_limits() -> Option<(u64, u64, u64)> {
    static L: OnceLock<Option<(u64, u64, u64)>> = OnceLock::new();
    *L.get_or_init(|| {
        let v = std::env::var("VICTORY_METAL_EVICT").unwrap_or_default();
        let v = v.trim();
        if v.is_empty() {
            return Some((3 << 30, 30, 256 << 20));
        }
        if v == "off" || v == "0" {
            tracing::info!("VICTORY_METAL_EVICT=off: cold title textures kept for the run");
            return None;
        }
        let mut it = v.split(',');
        let mb = it.next().and_then(|x| x.trim().parse::<u64>().ok()).unwrap_or(3072).max(256);
        let age = it.next().and_then(|x| x.trim().parse::<u64>().ok()).unwrap_or(30).max(1);
        let unused = it.next().and_then(|x| x.trim().parse::<u64>().ok()).unwrap_or(mb / 2).max(64);
        tracing::info!(
            total_mb = mb,
            min_age = age,
            unused_mb = unused,
            "VICTORY_METAL_EVICT: cold textures evicted past these, once unused this long"
        );
        Some((mb << 20, age, unused << 20))
    })
}

/// `VICTORY_METAL_EVICT_STATS=1` (off by default; diagnostics, 9 Dec): every 300 frames, how many cold textures
/// [`evict_unused`] dropped and how many of those were made again since (and how soon), with the live and unused MB.
fn evict_stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_EVICT_STATS").is_ok_and(|v| v == "1"))
}
/// Keys `evict_unused` dropped (with the frame), for `VICTORY_METAL_EVICT_STATS`.
static EVICTED_KEYS: Mutex<Option<HashMap<(MemoryKey, u64), u64>>> = Mutex::new(None);
/// Evicted count, evicted bytes, re-made count, frames from eviction to re-making (sum), since the last stats line.
static EVICT_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `VICTORY_METAL_EVICT_STATS`: a texture made at `key` (not one remade with more usage).
fn note_made(key: &(MemoryKey, u64)) {
    let mut ev = EVICTED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = ev.as_mut().and_then(|m| m.remove(key)) {
        EVICT_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        EVICT_COUNTS[3].fetch_add(crate::frame::current().saturating_sub(at), Ordering::Relaxed);
    }
}

/// mac (`VICTORY_METAL_TARGET_EVICT=1`, off unless set): lets go of the
/// render targets the title has done with. A target is otherwise kept for
/// good ([`forget_at`] keeps it, the pass below skips it), which is right
/// while the title makes and releases the resources of its alias pool over
/// the same memory frame after frame, and wrong after its frame reset (a
/// change in the settings menu that "resets", `victory_hle::settings`): the
/// title gives its targets back and makes them all again, the old ones stay
/// beside the new, and the render-target heaps go from 1.76 to 3.1 to 3.2
/// GiB at each reset measured (three sessions on a 24 GB M5 Pro, 6
/// December 2026), with the device then at 16 to 17 of its 17.8 GiB.
///
/// Only a target the title gave up at a frame reset goes (its last resource
/// released within [`RESET_FRAMES`] of the reset's begin, and not looked up
/// since). A first form let any target go that nothing had used for a
/// while, and in a session of twelve minutes with no reset it let five go,
/// 2 MiB each: targets the title drew once and may sample again much
/// later, whose contents nothing can make again. Not shown to have cost a
/// picture, and not worth the doubt.
///
/// A target goes when, for [`TARGET_AGE`] frames, nothing looked it up, at
/// this look no texture of the title's of its size stands at its memory
/// (`crate::resource::texture_stands_at`), and nothing but the table holds
/// it (no heap slot's view, no command list on its way). Its Metal objects
/// are released as any texture's are ([`MetalTexture`]'s drop). Should the
/// title make a resource of that size there again later, it gets a new
/// texture with nothing in it, as a new resource's contents are the
/// title's to set.
/// The frame up to which the title's frame reset counts as running (0:
/// none seen yet).
static RESET_UNTIL: AtomicU64 = AtomicU64::new(0);
/// Frames after a reset begins in which a target's release is the reset's:
/// The title gives its targets back at the reset and may hold a release
/// some frames past the GPU's last use.
const RESET_FRAMES: u64 = 120;

/// The title's frame reset begins (through `crate::live::frame_reset_begins`, which nothing calls at present): the render
/// targets whose resources it releases from here on are the old ones it is
/// about to make again.
pub(crate) fn frame_reset_begins() {
    RESET_UNTIL.store(crate::frame::current() + RESET_FRAMES, Ordering::Relaxed);
}

fn target_evict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_TARGET_EVICT");
        if on {
            tracing::info!("VICTORY_METAL_TARGET_EVICT: a render target the title gave up at its frame reset is released");
        }
        on
    })
}

/// Texture resources of the title's released lately: memory, width, height
/// and the frame, the newest last.
static RELEASED: Mutex<VecDeque<(usize, u32, u32, u64)>> = Mutex::new(VecDeque::new());
const RELEASED_KEPT: usize = 16384;

/// A resource of the title's of `width` x `height` at `memory` was released
/// (`crate::resource`): noted, for [`mark_reset_orphans`]. Targets are not
/// in [`BY_MEMORY`], and the memory's list of resources is no guide either:
/// after a reset the title makes its new targets over the old ones' memory,
/// so the list is never empty and [`forget_at`] is not called.
pub(crate) fn resource_released(memory: u64, width: u64, height: u32) {
    if !target_evict() {
        return;
    }
    let mut released = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
    if released.len() >= RELEASED_KEPT {
        released.pop_front();
    }
    released.push_back((memory as usize, width as u32, height, crate::frame::current()));
}

/// Marks the targets whose resource the title released at its last frame
/// reset: from the frame before the reset's first callback (the title gives
/// its alias pool back ahead of the callbacks) to [`RESET_FRAMES`] after it.
fn mark_reset_orphans() {
    let until = RESET_UNTIL.load(Ordering::Relaxed);
    if until == 0 {
        return;
    }
    let begin = until - RESET_FRAMES;
    let gone: std::collections::HashSet<(usize, u32, u32)> = {
        let mut released = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = std::collections::HashSet::new();
        released.retain(|&(memory, width, height, frame)| {
            let in_reset = frame + 1 >= begin && frame <= until;
            if in_reset {
                gone.insert((memory, width, height));
            }
            // What is older than the reset is no longer of use; what is newer stays for the next.
            !in_reset && frame > until
        });
        gone
    };
    if gone.is_empty() {
        return;
    }
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    for t in map.iter().flat_map(|m| m.values()).filter(|t| t.target) {
        if gone.contains(&(t.memory, t.width, t.height)) {
            t.reset_orphan.store(true, Ordering::Relaxed);
        }
    }
}

fn in_frame_reset() -> bool {
    let until = RESET_UNTIL.load(Ordering::Relaxed);
    until != 0 && crate::frame::current() <= until
}

fn evict_dead_targets(frame: u64) {
    /// Frames without a look-up before a target may go: some ten seconds.
    const TARGET_AGE: u64 = 300;
    if !target_evict() {
        return;
    }
    mark_reset_orphans();
    // The old ones first, without the liveness look: a frame's targets are looked up in that frame.
    let old: Vec<((MemoryKey, u64), usize, u32, u32)> = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { return };
        m.iter()
            .filter(|(_, t)| {
                t.target
                    && t.reset_orphan.load(Ordering::Relaxed)
                    && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= TARGET_AGE
            })
            .map(|(&k, t)| (k, t.memory, t.width, t.height))
            .collect()
    };
    if old.is_empty() {
        return;
    }
    let mut evicted = Vec::new();
    {
        // Freeze owner registration until the table removals are complete.
        let owners = crate::resource::texture_owners();
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_mut() else { return };
        for &(k, memory, width, height) in &old {
            if owners.stands_at(memory as u64, width, height) {
                continue;
            }
            // Not one looked up since the list was made (in use again), and not one anything else holds: a heap
            // slot's view of it is used frame after frame with no look-up, and a look-up after it had left the
            // table would make a second texture of the same memory beside the one the slot shows (a session with
            // one such target let go ended its next frames in two GPU address faults). Under this lock nothing
            // can take a new hold of it.
            let still = m.get(&k).is_some_and(|t| {
                t.target
                    && t.reset_orphan.load(Ordering::Relaxed)
                    && Arc::strong_count(t) == 1
                    && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= TARGET_AGE
            });
            if still && let Some(t) = m.remove(&k) {
                t.evicted.store(true, Ordering::Release);
                evicted.push((k, t));
            }
        }
        // Keep the map locked until its reverse index is updated. A texture
        // inserted at the same key cannot then lose its new index entry.
        if !evicted.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (k, t) in &evicted {
                    if let Some(v) = bm.get_mut(&t.memory) {
                        v.retain(|x| x != k);
                        if v.is_empty() {
                            bm.remove(&t.memory);
                        }
                    }
                }
            }
        }
    }
    if evicted.is_empty() {
        return;
    }
    let bytes: u64 = evicted.iter().map(|(_, t)| t.est_bytes).sum();
    if super::governor::over() > 0 {
        super::governor::add(super::governor::TARGETS, evicted.len() as u64);
        super::governor::add(super::governor::TARGET_BYTES, bytes);
    }
    tracing::info!(
        frame,
        targets = evicted.len(),
        mib = bytes >> 20,
        "metal: render targets the title has done with released (VICTORY_METAL_TARGET_EVICT)"
    );
    drop(evicted);
}

/// For the alias pool's line (`super::poolheap`): the textures the GPU
/// writes now, how many of them stand at an address in `ranges`, how many
/// are placed in a heap of the pool's, and how many of an earlier placement
/// wait to be let go ([`STALE`]).
pub(super) fn targets_in(ranges: &[(usize, usize)]) -> (usize, usize, usize, usize) {
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let (mut targets, mut inside, mut placed) = (0, 0, 0);
    for t in map.iter().flat_map(|m| m.values()).filter(|t| t.target) {
        targets += 1;
        inside += usize::from(ranges.iter().any(|&(s, e)| s <= t.memory && t.memory < e));
        placed += usize::from(t.pool.is_some());
    }
    (targets, inside, placed, STALE.lock().unwrap_or_else(|e| e.into_inner()).len())
}

/// mac (`VICTORY_METAL_ALIAS_SHARE`): textures placed in the alias pool's
/// heap for a placement of the pool the title has given back
/// (`super::poolheap::stale`), out of [`TEXTURES`] and kept here while a
/// heap slot's view or a list on its way still holds them.
static STALE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Takes the textures of an earlier placement of the alias pool out of the
/// table (one asked for again is made at its place in the new layout by
/// [`texture_of`]; one not asked for is of no use to any resource of the
/// new pool), and lets those go that nothing else holds. A heap the new
/// layout did not fit in goes back to the system with the last of them.
fn evict_stale_pool() {
    if !super::poolheap::share() {
        return;
    }
    // Gather removed textures while holding the map, then take STALE after
    // releasing it. texture_of takes these locks in the opposite order.
    let mut removed = Vec::new();
    {
        let old: Vec<(MemoryKey, u64)> = {
            let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { return };
            m.iter().filter(|(_, t)| of_old_pool(t)).map(|(&k, _)| k).collect()
        };
        if !old.is_empty() {
            let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for k in old {
                    if m.get(&k).is_some_and(|t| of_old_pool(t))
                        && let Some(t) = m.remove(&k)
                    {
                        t.evicted.store(true, Ordering::Release);
                        removed.push(t);
                    }
                }
            }
        }
    }
    let mut stale = STALE.lock().unwrap_or_else(|e| e.into_inner());
    stale.extend(removed);
    let before = stale.len();
    // Under this lock nothing takes a new hold of one: it is in no table.
    stale.retain(|t| Arc::strong_count(t) > 1);
    // One replaced earlier by a texture with more usage ([`REMADE`] keeps those for the heap slots that may name
    // them) holds its heap too: of an earlier placement, it goes as soon as nothing else holds it.
    let remade = {
        let mut remade = REMADE.lock().unwrap_or_else(|e| e.into_inner());
        let before = remade.len();
        remade.retain(|t| !(of_old_pool(t) && Arc::strong_count(t) == 1));
        before - remade.len()
    };
    let gone = (before - stale.len() + remade) as u64;
    if gone != 0 {
        super::poolheap::count(super::poolheap::STALE_GONE, gone);
        let held: Vec<String> = stale
            .iter()
            .take(4)
            .map(|t| {
                format!(
                    "{:#x} {}x{} format {} usage {:#x}: {} holders, {} heap slots, listed {}",
                    t.memory,
                    t.width,
                    t.height,
                    t.format,
                    t.usage,
                    Arc::strong_count(t) - 1,
                    t.live_slots.load(Ordering::Relaxed),
                    t.listed.load(Ordering::Relaxed),
                )
            })
            .collect();
        tracing::info!(
            gone,
            waiting = stale.len(),
            held = ?held,
            "metal alias pool: textures of a placement the title gave back let go (VICTORY_METAL_ALIAS_SHARE)"
        );
    }
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
///
/// mac (`VICTORY_METAL_GOVERNOR=1`, `super::governor`): while the device's
/// memory is past the governor's target the fixed thresholds below do not
/// hold the pass back: the longest unused go until what was let go covers
/// the excess, whatever the sum of the unused.
pub(crate) fn evict_unused(frame: u64) {
    let mut sweep = eviction_sweep::Sweep::start(frame);
    tidy_prepared(frame);
    evict_dead_targets(frame);
    evict_stale_pool();
    super::poolheap::frame(frame);
    let stats = evict_stats();
    let limits = evict_limits();
    // What the governor asks to be let go: the bytes past its target (0: at or under it, or off).
    let over = super::governor::over();
    if limits.is_none() && !stats && over == 0 {
        return;
    }
    // With `VICTORY_METAL_EVICT=off` only the governor, when it asks, takes textures unused for 30 frames.
    let (total_high, min_age, unused_high) = limits.unwrap_or((u64::MAX, if over > 0 { 30 } else { u64::MAX }, u64::MAX));
    let pressure_age = if over > 0 { super::governor::eviction_age(min_age) } else { min_age };
    let unused_low = unused_high / 4;
    let (live_b, unused_b, mut cands) = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { return };
        if let Some(sweep) = &mut sweep {
            sweep.counts.examined = m.len() as u64;
        }
        let (mut lb, mut ub) = (0u64, 0u64);
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        for (&k, t) in m {
            if t.target {
                continue;
            }
            if t.live_slots.load(Ordering::Acquire) > 0 {
                lb += t.est_bytes;
            } else {
                ub += t.est_bytes;
                let lu = t.last_used.load(Ordering::Relaxed);
                if frame.saturating_sub(lu) >= pressure_age {
                    cands.push((lu, k, t.memory, t.est_bytes));
                }
            }
        }
        (lb, ub, cands)
    };
    if let Some(sweep) = &mut sweep {
        sweep.counts.examined_bytes = live_b + unused_b;
        sweep.counts.eligible = cands.len() as u64;
        sweep.counts.eligible_bytes = cands.iter().map(|&(_, _, _, bytes)| bytes).sum();
    }
    if std::env::var_os("VICTORY_METAL_MEMLOG").is_some() && frame.is_multiple_of(60) {
        tracing::info!(frame, live_mb = live_b >> 20, unused_mb = unused_b >> 20, cold = cands.len(), "metal textures: live slots / unused (evict_unused)");
        if view_levels() {
            tracing::info!(
                frame,
                small = VIEW_SMALL.load(Ordering::Relaxed),
                provisional = VIEW_PROVISIONAL.load(Ordering::Relaxed),
                grown = VIEW_GROWN.load(Ordering::Relaxed),
                shrunk = VIEW_SHRUNK.load(Ordering::Relaxed),
                given_up = VIEW_GIVEN_UP.load(Ordering::Relaxed),
                "metal textures: made from their views' first level (VICTORY_METAL_TEX_VIEW_LEVELS; counts since the start)"
            );
        }
        if crate::switch::on("VICTORY_METAL_MIP_CENSUS") {
            mip_census(frame);
        }
    }
    if stats && frame.is_multiple_of(300) {
        let c: Vec<u64> = EVICT_COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
        let remembered = {
            let mut ev = EVICTED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let m = ev.get_or_insert_with(HashMap::new);
            m.retain(|_, at| frame.saturating_sub(*at) < 18_000);
            m.len()
        };
        tracing::info!(
            "VICTORY_METAL_EVICT_STATS frame {frame}: evicted {} ({} MB), re-made {} of the evicted (mean {:.0} frames after), live {} MB, unused {} MB, remembered {remembered}",
            c[0],
            c[1] >> 20,
            c[2],
            if c[2] > 0 { c[3] as f64 / c[2] as f64 } else { 0.0 },
            live_b >> 20,
            unused_b >> 20
        );
    }
    let fixed = limits.is_some() && (unused_b > unused_high || live_b + unused_b > total_high);
    if (fixed || over > 0) && !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        // Let go so far, and of that what the thresholds alone would have kept.
        let (mut gone_b, mut for_target) = (0u64, [0u64; 2]);
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        {
            let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for (_, k, mem, sz) in cands {
                    let fixed_done = !fixed || (rem_unused <= unused_low && live_b + rem_unused <= total_high);
                    if fixed_done && gone_b >= over {
                        break;
                    }
                    let required_age = if gone_b < over { pressure_age } else { min_age };
                    let age = m.get(&k).and_then(|t| {
                        if t.target || t.live_slots.load(Ordering::Acquire) != 0 {
                            return None;
                        }
                        let age = frame.saturating_sub(t.last_used.load(Ordering::Relaxed));
                        (age >= required_age).then_some(age)
                    });
                    if let Some(age) = age && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        rem_unused = rem_unused.saturating_sub(sz);
                        gone_b += sz;
                        if fixed_done || age < min_age {
                            for_target = [for_target[0] + 1, for_target[1] + sz];
                        }
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            // Match texture insertion's TEXTURES then BY_MEMORY lock order.
            // This keeps a replacement at the same key from being unindexed.
            if !by_remove.is_empty() {
                let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(bm) = by.as_mut() {
                    for (mem, k) in &by_remove {
                        if let Some(v) = bm.get_mut(mem) {
                            v.retain(|x| x != k);
                            if v.is_empty() {
                                bm.remove(mem);
                            }
                        }
                    }
                }
            }
        }
        let removed_bytes = if stats || sweep.is_some() {
            evicted.iter().map(|t| t.est_bytes).sum::<u64>()
        } else {
            0
        };
        if let Some(sweep) = &mut sweep {
            sweep.counts.removed = evicted.len() as u64;
            sweep.counts.removed_bytes = removed_bytes;
        }
        if stats && !evicted.is_empty() {
            EVICT_COUNTS[0].fetch_add(evicted.len() as u64, Ordering::Relaxed);
            EVICT_COUNTS[1].fetch_add(removed_bytes, Ordering::Relaxed);
            let mut ev = EVICTED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let m = ev.get_or_insert_with(HashMap::new);
            for (_, k) in &by_remove {
                m.insert(*k, frame);
            }
        }
        if for_target[0] > 0 {
            super::governor::add(super::governor::TEXTURES, for_target[0]);
            super::governor::add(super::governor::TEXTURE_BYTES, for_target[1]);
        }
        drop(evicted);
    }
}
/// Diagnostics (`VICTORY_METAL_MIP_CENSUS=1` with `VICTORY_METAL_MEMLOG`, after the line above): what the
/// sampled textures heap slots view would take if each were made from the
/// finest level a view of the title's has named ([`note_viewed_mip`]), beside
/// what they take now and what their whole chains would. Sizes are the
/// title's own for the chain, a quarter a level; counts only, nothing here
/// changes what is made.
///
/// `by_level[v]`: textures whose finest viewed level is `v` (the last entry:
/// that or coarser) and their whole chains' MB. `by_held` and `held_mb`: the
/// same by the finest level whose memory holds anything (not unmapped or all
/// zeros in every slice when last looked at; `unknown`: never looked at, or
/// being looked at now, counted whole). `cut`: textures whose views
/// name a level `VICTORY_METAL_TEX_MIP_DROP` left out, and the MB those
/// levels would add.
fn mip_census(frame: u64) {
    const LEVELS: usize = 7;
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = map.as_ref() else { return };
    let (mut whole, mut now, mut viewed, mut cut_bytes) = (0u64, 0u64, 0u64, 0u64);
    let (mut textures, mut unviewed, mut cut) = (0u32, 0u32, 0u32);
    let mut by_level = [(0u32, 0u64); LEVELS];
    // By the finest level that holds anything: a level whose every slice was
    // found unmapped or all zeros when it was last looked at holds nothing.
    let (mut held, mut unknown) = (0u64, 0u32);
    // By the finest level the last view of each shows: its first level or its
    // LOD clamp. `sharper`: textures that show a level the drop left out;
    // `blurred`: textures with a drop whose last view has a clamp.
    let (mut clamped, mut least_clamped, mut unclamped, mut sharper, mut blurred) = (0u64, 0u64, 0u32, 0u32, 0u32);
    let mut by_clamp = [(0u32, 0u64); LEVELS];
    let mut by_held = [(0u32, 0u64); LEVELS];
    // The title memory the chains lie in, each byte once: textures of
    // different descriptions over the same memory count once here.
    let mut ranges: Vec<(usize, usize, &MetalTexture)> = Vec::new();
    for t in m.values() {
        if t.target || t.gpu_written.load(Ordering::Relaxed) || t.live_slots.load(Ordering::Relaxed) == 0 {
            continue;
        }
        let full = t.est_bytes << (2 * t.drop);
        let from = |level: u32| full >> (2 * level.min(t.mips.saturating_sub(1)).min(15));
        textures += 1;
        whole += full;
        ranges.push((t.memory, t.memory + full as usize, t.as_ref()));
        now += from(t.drop);
        let v = match t.min_viewed_mip.load(Ordering::Relaxed) {
            u8::MAX => {
                unviewed += 1;
                t.drop
            }
            v => u32::from(v),
        };
        viewed += from(v);
        let slot = &mut by_level[(v as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        if v < t.drop {
            cut += 1;
            cut_bytes += from(v) - from(t.drop);
        }
        let mips = t.mips.max(1) as usize;
        let finest = match t.state.try_lock() {
            Ok(st) if !st.hashes.is_empty() && st.hashes.len() % mips == 0 => {
                (0..mips).find(|&level| st.hashes.iter().skip(level).step_by(mips).any(|&h| h != 1)).map(|level| level as u32)
            }
            _ => None,
        };
        let finest = finest.unwrap_or_else(|| {
            unknown += 1;
            0
        });
        held += from(finest);
        let slot = &mut by_held[(finest as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        let (last, least) = (t.last_clamp.load(Ordering::Relaxed), t.least_clamp.load(Ordering::Relaxed));
        if last == u8::MAX {
            unclamped += 1;
        }
        // A view shows nothing finer than its first level or its clamp.
        let shown = |c: u8| if c == u8::MAX { v } else { v.max(u32::from(c)) };
        clamped += from(shown(last));
        least_clamped += from(shown(least));
        let slot = &mut by_clamp[(shown(last) as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        if shown(last) < t.drop {
            sharper += 1;
        } else if t.drop > 0 && last != u8::MAX && last > 0 {
            blurred += 1;
        }
    }
    ranges.sort_unstable_by_key(|&(from, to, _)| (from, std::cmp::Reverse(to)));
    let (mut distinct, mut end, mut shared) = (0u64, 0usize, 0u32);
    // How a texture overlaps the one before it that reaches furthest (count,
    // overlapping bytes): the same memory whole (`twins`, and of those the ones
    // that differ in format only, or in size or levels), the same start with
    // another length (`resized`), wholly inside it from a later start
    // (`inner`), or across its end (`across`). `big`: the largest overlaps.
    let (mut twins, mut twin_format, mut twin_shape, mut resized, mut inner, mut across) =
        ((0u32, 0u64), (0u32, 0u64), (0u32, 0u64), (0u32, 0u64), (0u32, 0u64), (0u32, 0u64));
    let mut cover: Option<(usize, usize, &MetalTexture)> = None;
    let mut big: Vec<(u64, String)> = Vec::new();
    for &(from, to, t) in &ranges {
        if from < end {
            shared += 1;
            if let Some((cf, ct, c)) = cover {
                let bytes = (to.min(ct) - from) as u64;
                let shape = |x: &MetalTexture| (x.width, x.height, x.depth_or_layers, x.mips, x.kind);
                let class = if from == cf && to == ct {
                    twins = (twins.0 + 1, twins.1 + bytes);
                    if shape(t) == shape(c) {
                        twin_format = (twin_format.0 + 1, twin_format.1 + bytes);
                        "twin-format"
                    } else {
                        twin_shape = (twin_shape.0 + 1, twin_shape.1 + bytes);
                        "twin-shape"
                    }
                } else if from == cf {
                    resized = (resized.0 + 1, resized.1 + bytes);
                    "resized"
                } else if to <= ct {
                    inner = (inner.0 + 1, inner.1 + bytes);
                    "inner"
                } else {
                    across = (across.0 + 1, across.1 + bytes);
                    "across"
                };
                if big.len() < 400 {
                    let say = |x: &MetalTexture| {
                        format!(
                            "{}x{}x{} m{} k{} f{}/c{} d{} s{} a{}",
                            x.width,
                            x.height,
                            x.depth_or_layers,
                            x.mips,
                            x.kind,
                            x.format,
                            x.console_format,
                            x.drop,
                            x.live_slots.load(Ordering::Relaxed),
                            frame.saturating_sub(x.last_used.load(Ordering::Relaxed))
                        )
                    };
                    big.push((bytes, format!("{class} +{:#x} {}K [{}] in [{}]", from - cf, bytes >> 10, say(t), say(c))));
                }
            }
        }
        distinct += to.saturating_sub(from.max(end)) as u64;
        if to > end || cover.is_none() {
            cover = Some((from, to, t));
        }
        end = end.max(to);
    }
    // What the next texture's start says of each: mips lie smallest first, so
    // a level that ends past the start of the next texture in memory is not
    // this texture's (the title gave it less memory than its whole chain:
    // only its coarser levels are streamed in, or it is gone and its memory
    // is another's). `backed[d]`: the MB with `MIP_DROP=d` if no such level
    // were made, beside `plain[d]` as textures are made now; `by_backed`: by
    // the finest level that is its own (count/whole MB; the last entry:
    // that or coarser). One slice only; others count whole.
    let (mut plain, mut backed) = ([0u64; 3], [0u64; 3]);
    let mut by_backed = [(0u32, 0u64); LEVELS];
    let (mut partly, mut wholly): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    // By the views made: `last[d]`: the MB with `MIP_DROP=d` if each texture
    // began at the first level of its last view; `by_last`: count/whole MB by
    // that level. Of the textures whose last view begins at level 3 or
    // coarser (`coarse`): how many ever had a view from level 0, 1 or 2
    // (`coarse_finer`), and one with no description (`coarse_whole`).
    let mut last = [0u64; 3];
    // By the heap slots that show each now: `live[d]`: the MB with
    // `MIP_DROP=d` if each texture began at the finest level a slot's view
    // names; `by_live`: count/whole MB by that level; `both`: textures shown
    // from level 3 or coarser by one slot and from a finer level by another.
    let mut live = [0u64; 3];
    let mut by_live = [(0u32, 0u64); LEVELS];
    let mut both = (0u32, 0u64);
    let (mut waiting, mut stuck) = ((0u32, 0u64), (0u32, 0u64));
    let mut by_last = [(0u32, 0u64); LEVELS];
    let (mut coarse, mut coarse_finer, mut coarse_whole) = (0u32, 0u32, 0u32);
    for (i, &(from, to, t)) in ranges.iter().enumerate() {
        let full = (to - from) as u64;
        let level_from = |level: u32| full >> (2 * level.min(t.mips.saturating_sub(1)).min(15));
        let next = ranges[i + 1..].iter().map(|r| r.0).find(|&start| start > from).filter(|&start| start < to);
        let own = match next {
            Some(start) if t.depth_or_layers <= 1 && t.spans.len() >= t.mips as usize => {
                let room = start - from;
                (0..t.mips).find(|&level| t.spans[level as usize].1 <= room).unwrap_or(t.mips.saturating_sub(1))
            }
            _ => 0,
        };
        let slot = &mut by_backed[(own as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        if (own >= 3 && partly.len() < 8) || (own == 0 && t.width >= 1024 && wholly.len() < 4) {
            let words = t.last_view.iter().map(|w| format!("{:x}", w.load(Ordering::Relaxed))).collect::<Vec<_>>().join(",");
            let text = format!(
                "{}x{} m{} c{} own{own} room{:#x} of {:#x} spans{:?} view[{words}]",
                t.width,
                t.height,
                t.mips,
                t.console_format,
                next.map_or(0, |start| start - from),
                full,
                t.spans.iter().take(4).map(|s| s.1).collect::<Vec<_>>()
            );
            if own >= 3 { partly.push(text) } else { wholly.push(text) }
        }
        let droppable = !t.target && t.samples == 1 && matches!(t.kind, kind::TWO | kind::TWO_ARRAY) && t.width.max(t.height) >= 1024;
        let made: [u32; 5] = std::array::from_fn(|i| t.views_made[i].load(Ordering::Relaxed));
        // A 2D view's first level is its word 4; other views count from 0.
        let last_level = if made[..4].iter().any(|&n| n != 0) && t.last_view[1].load(Ordering::Relaxed) == 4 {
            t.last_view[4].load(Ordering::Relaxed).min(t.mips.saturating_sub(1))
        } else {
            0
        };
        let slot = &mut by_last[(last_level as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        if last_level >= 3 {
            coarse += 1;
            coarse_finer += u32::from(made[..3].iter().any(|&n| n != 0));
            coarse_whole += u32::from(made[4] != 0);
        }
        let slots: [u32; 4] = std::array::from_fn(|i| t.slot_levels[i].load(Ordering::Relaxed));
        // `VICTORY_METAL_TEX_VIEW_LEVELS`: textures a heap slot shows from a
        // level they lack (above `MIP_DROP`'s own): `waiting` within the
        // frames a finer view must stand, `stuck` past them (the slot was not
        // looked at again, or the texture not made again).
        if t.drop > t.floor && slots.iter().take(t.drop as usize).any(|&n| n != 0 && n < 1 << 30) {
            let since = t.finer_since.load(Ordering::Relaxed);
            if since != u64::MAX && frame.saturating_sub(since) <= FINER_STALE {
                waiting = (waiting.0 + 1, waiting.1 + full);
            } else {
                stuck = (stuck.0 + 1, stuck.1 + full);
            }
        }
        // Counts that went below zero (a race of this census with a slot's write) read as none.
        let live_level = slots.iter().position(|&n| n != 0 && n < 1 << 30).map_or(0, |level| level as u32).min(t.mips.saturating_sub(1));
        let slot = &mut by_live[(live_level as usize).min(LEVELS - 1)];
        *slot = (slot.0 + 1, slot.1 + full);
        if live_level < 3 && slots[3] != 0 && slots[3] < 1 << 30 {
            both = (both.0 + 1, both.1 + full);
        }
        for d in 0..3u32 {
            let drop = if droppable { d.min(t.mips.saturating_sub(4)) } else { 0 };
            plain[d as usize] += level_from(drop);
            backed[d as usize] += level_from(drop.max(own));
            last[d as usize] += level_from(drop.max(last_level));
            live[d as usize] += level_from(drop.max(live_level));
        }
    }
    let mbs = |b: [u64; 3]| b.iter().map(|b| (b >> 20).to_string()).collect::<Vec<_>>().join(" ");
    let (plain, backed, last, live) = (mbs(plain), mbs(backed), mbs(last), mbs(live));
    let by_live = by_live.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    let by_last = by_last.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    let by_backed = by_backed.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    big.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
    let big = big.iter().step_by((big.len() / 10).max(1)).take(10).map(|(_, s)| s.as_str()).collect::<Vec<_>>().join("; ");
    let pair = |(n, b): (u32, u64)| format!("{n}/{}", b >> 20);
    let by_clamp = by_clamp.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    let by_held = by_held.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    let by_level = by_level.iter().map(|&(n, b)| format!("{n}/{}", b >> 20)).collect::<Vec<_>>().join(" ");
    tracing::info!(
        frame,
        textures,
        whole_mb = whole >> 20,
        now_mb = now >> 20,
        viewed_mb = viewed >> 20,
        unviewed,
        cut,
        cut_mb = cut_bytes >> 20,
        by_level,
        held_mb = held >> 20,
        unknown,
        by_held,
        distinct_mb = distinct >> 20,
        shared,
        twins = pair(twins),
        twin_format = pair(twin_format),
        twin_shape = pair(twin_shape),
        resized = pair(resized),
        inner = pair(inner),
        across = pair(across),
        plain,
        backed,
        by_backed,
        last,
        by_last,
        coarse,
        coarse_finer,
        coarse_whole,
        live,
        by_live,
        both = pair(both),
        waiting = pair(waiting),
        stuck = pair(stuck),
        partly = partly.join("; "),
        wholly = wholly.join("; "),
        big,
        shown_mb = clamped >> 20,
        least_shown_mb = least_clamped >> 20,
        unclamped,
        sharper,
        blurred,
        by_clamp,
        "metal textures: mip census (sampled, in heap slots; by_level is count/whole MB by finest viewed level)"
    );
}

/// A texture in [`VIEWED`], with a copy of its tracker's bit (`u32::MAX`:
/// none known) so that a clean texture is passed over without reading the
/// texture itself (`VICTORY_METAL_VIEWED_SCAN`).
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    bit: AtomicU32,
}

impl ViewedEntry {
    fn new(tex: Arc<MetalTexture>) -> Self {
        Self { tex, bit: AtomicU32::new(u32::MAX) }
    }
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// Trackers taken off textures ([`MetalTexture::take_tracked`]), and their
/// count at the end of [`refresh_viewed`]'s last sweep.
static TRACKERS_TAKEN: AtomicU64 = AtomicU64::new(0);
static TRACKERS_SWEPT: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_METAL_VIEWED_SCAN=1`: [`refresh_viewed`]
/// goes through [`VIEWED`] under its read lock, passing over each texture
/// whose tracker's bit it keeps and the write watch calls clean, and takes
/// the write lock to drop the textures no slot views only every eighth
/// frame. Textures queued mid-frame ([`add_slot`], [`note_viewed_mip`]) are
/// taken into the frame's first pass rather than dropped from the queue.
///
/// A bit kept for a texture whose tracker was since taken off (a dead
/// texture's, or one made again wider, `VICTORY_METAL_TRACK_LEVELS`) may
/// name another texture's tracker by now: any tracker taken off since the
/// last sweep ([`TRACKERS_TAKEN`]) makes the next pass a sweep, which reads
/// every texture's bit again.
fn viewed_scan() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_VIEWED_SCAN");
        if on {
            tracing::info!("VICTORY_METAL_VIEWED_SCAN=1: the viewed textures are scanned under a read lock, the dead ones swept every 8 frames");
        }
        on
    })
}
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether a texture requests a refresh before the next submission.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Queues a CPU-fed texture for upload before the next submission, once: one
/// never uploaded, one a view asks more of, or one whose memory was written or
/// went unwatched since its upload (while no slot viewed it the frame's first
/// pass passed it over). Whether a slot viewing it now waits for an upload.
pub(crate) fn queue_upload(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.card || t.layout.is_none() || t.gpu_written.load(Ordering::Relaxed) {
        return false;
    }
    let tried = t.tried.load(Ordering::Relaxed);
    let stale = tried
        && match t.tracked_state.load(Ordering::Acquire) {
            0 => true,
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                bit == u32::MAX || !crate::watch::clean_bit(Some(bit))
            }
            FINAL => t.final_stale(),
            _ => false,
        };
    if stale {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    let waits = stale || !tried || t.needs_mip_upload.load(Ordering::Acquire);
    if waits {
        let mut pending = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        if !t.upload_queued.swap(true, Ordering::Relaxed) {
            pending.push(t.clone());
            HAS_UNTRIED.store(true, Ordering::Release);
        }
    }
    waits
}

fn take_uploads() -> Vec<Arc<MetalTexture>> {
    if !has_untried() {
        return Vec::new();
    }
    let mut pending = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
    let work = std::mem::take(&mut *pending);
    for t in &work {
        t.upload_queued.store(false, Ordering::Relaxed);
    }
    HAS_UNTRIED.store(false, Ordering::Release);
    work
}

/// `VICTORY_METAL_UNTRACKED_NOTICE=1` (off by default; `count`: only counts
/// what it would do): a viewed texture the write watch does not track
/// (`tracked_state` 2: part of its memory was not mapped when it was first
/// seen, as a streamed texture's finer mips are not yet) is uploaded at the
/// next submission after the runtime remaps title memory in its range or
/// writes it where the watch does not see it (DirectStorage, kernel reads),
/// and a remap retries its tracking. Without it such a texture is only
/// checked in turn, [`CHECKS_PER_FRAME`] a frame: a mip the title streams in
/// and maps while it draws shows black (its pages zero-filled while
/// unmapped) or half-filled for as many frames as its turn takes.
fn untracked_notice_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_UNTRACKED_NOTICE") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                "VICTORY_METAL_UNTRACKED_NOTICE: viewed textures the write watch does not track are uploaded after a remap or an unseen write in their memory"
            );
        }
        mode
    })
}

/// `VICTORY_METAL_EAGER_MIPS=all` (off by default; `1`: only levels written
/// after the texture's first upload; `count` only counts): a texture's
/// levels finer than any shader view of it has asked for yet are uploaded
/// with the rest at its first upload, and later as soon as the title writes
/// them, not when a view first asks.
///
/// The uploader leaves out the levels finer than the finest a view has
/// asked for (`min_viewed_mip`), and a write there only updates their page
/// hashes. The title loads a texture's levels and views it from a coarse
/// level first (far away), then rewrites the view to start at a finer one
/// as the camera nears. We build the new view's entry when we see it, at a
/// submission, and its level's first upload goes behind every submission
/// before: the GPU work still queued from them that reads the slot samples
/// a level never uploaded (zeros, black, or what the texture's memory held
/// before). Walking, that is a surface that goes black for a frame, then
/// sharp. Harness, 9 Dec (walking indoors, 17-25 a frame either way): with
/// `1` as many such levels as without, since their data was in memory
/// before the texture's first upload; `all` uploads them then.
///
/// Every mode counts, per frame: first uploads of a level views already
/// ask for in a texture uploaded before (each one a window where it showed
/// unloaded) and their KiB, and the levels uploaded early, with theirs.
fn eager_mips_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = EAGER_TEST.with(|m| m.get()) {
        return mode;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_EAGER_MIPS") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if v.trim() == "all" => 3,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                at_first_upload = mode == 3,
                "VICTORY_METAL_EAGER_MIPS: texture levels finer than any view asks for are uploaded once the title has them"
            );
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: [`eager_mips_mode`] on this thread.
    static EAGER_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_METAL_VIEW_HOLD_ORDER=1` (off by default; `count`: only counts; needs `VICTORY_METAL_VIEW_HOLD=1`):
/// closes two windows in which a held or new entry can reach the heap before its texture's data does. An upload is
/// taken (`tried` set, `needs_mip_upload` cleared) while it is still being detiled, before its stream is in the submit
/// queue: a slot written then on another thread was not held. And a slot held while that upload runs, for a texture
/// queued after the stream took its uploads, had its entry copied by that stream, ahead of the texture's data. Either
/// way queued GPU work, or the submission itself, samples a texture with nothing in it (black for a frame).
pub(crate) fn hold_order_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_VIEW_HOLD_ORDER") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                "VICTORY_METAL_VIEW_HOLD_ORDER: held entries wait for the stream that carries their texture's upload"
            );
        }
        mode
    })
}

/// The upload stream being built, and the last one in the submit queue.
static UPLOAD_EPOCH: AtomicU64 = AtomicU64::new(1);
static ENQUEUED_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The uploads taken so far are in the submit queue (`metal::queue::upload_viewed`).
pub(crate) fn uploads_enqueued() {
    ENQUEUED_EPOCH.store(UPLOAD_EPOCH.fetch_add(1, Ordering::AcqRel), Ordering::Release);
}

/// Whether an upload of `t` was taken and its stream is not in the submit queue yet.
pub(crate) fn upload_unqueued(t: &MetalTexture) -> bool {
    t.taken.load(Ordering::Acquire) > ENQUEUED_EPOCH.load(Ordering::Acquire)
}

/// `VICTORY_METAL_VIEW_RECHECK=1` (off by default; `count`: only counts): a texture uploaded before that a heap slot
/// starts viewing, and whose memory the write watch cannot call unchanged (its tracker was dropped while no slot named
/// it, or is marked written), is uploaded before the next submission, and with `VICTORY_METAL_VIEW_HOLD=1` the slot's
/// entry waits for that upload. Without it such a texture waits for the next frame's first submission, and draws before
/// then sample what its memory held when it was last in view: another picture, or black. The title streams new data
/// into memory it used before, and `VICTORY_METAL_EVICT` keeps textures out of view for far longer than 30 frames.
fn view_recheck_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_VIEW_RECHECK") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                "VICTORY_METAL_VIEW_RECHECK: a cached texture viewed again is checked before the next submission"
            );
        }
        mode
    })
}

/// Since the last line: slots that began viewing an uploaded texture whose tracker had been dropped, and one marked
/// written.
static RECHECK_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static RECHECK_LINE: AtomicU64 = AtomicU64::new(0);

fn recheck_viewed(t: &MetalTexture) {
    let mode = view_recheck_mode();
    if mode == 0 || t.layout.is_none() || t.gpu_written.load(Ordering::Relaxed) || !t.tried.load(Ordering::Acquire) {
        return;
    }
    let why = match t.tracked_state.load(Ordering::Acquire) {
        0 => 0,
        1 => {
            let bit = t.tracked_bit.load(Ordering::Relaxed);
            if bit == u32::MAX || crate::watch::clean_bit(Some(bit)) {
                return;
            }
            1
        }
        _ => return,
    };
    RECHECK_COUNTS[why].fetch_add(1, Ordering::Relaxed);
    if mode == 1 {
        t.needs_mip_upload.store(true, Ordering::Release);
    }
}

fn log_view_recheck(frame: u64) {
    if view_recheck_mode() == 0 {
        return;
    }
    let last = RECHECK_LINE.load(Ordering::Relaxed);
    if frame < last + 300 || RECHECK_LINE.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let c: Vec<u64> = RECHECK_COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    tracing::info!(
        "VICTORY_METAL_VIEW_RECHECK frame {frame}: slots that began viewing an uploaded texture with its tracker dropped {}, marked written {}",
        c[0], c[1]
    );
}

/// Since the last line: frames, late first uploads of viewed levels, levels
/// uploaded early, their KiB, and the late ones' KiB.
static EAGER_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EAGER_LINE: AtomicU64 = AtomicU64::new(0);

/// Once a frame: every 300 frames the line of [`eager_mips_mode`].
fn log_eager_mips(frame: u64) {
    if eager_mips_mode() == 0 {
        return;
    }
    EAGER_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let last = EAGER_LINE.load(Ordering::Relaxed);
    if frame < last + 300 || EAGER_LINE.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let c: Vec<u64> = EAGER_COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let per = |v: u64| v as f64 / c[0].max(1) as f64;
    tracing::info!(
        frame,
        late = format_args!("{:.2}", per(c[1])),
        late_kib = format_args!("{:.0}", per(c[4])),
        early = format_args!("{:.2}", per(c[2])),
        early_kib = format_args!("{:.0}", per(c[3])),
        "VICTORY_METAL_EAGER_MIPS per frame: first uploads of levels views already ask for (each a window where it showed unloaded) and their KiB, levels uploaded before any view asks and theirs"
    );
}

/// `VICTORY_METAL_KEEP_UNMAPPED=1` (off by default; `count`: only counts; 9 Dec): a page of a texture that held
/// uploaded data (a page hash of its bytes) and is now unmapped is left out of the re-upload, so the texture keeps
/// what it showed. Without it (and with `VICTORY_METAL_ZERO_UNMAPPED=1`) the page hashes as unmapped, differs, and
/// its rows are uploaded as zeros: walking, a facade or a walkway went black (or navy) in 64 KiB blocks for one frame
/// while the title moved the texture and its old descriptor was still in use (texq vtx-base-1/2: ~60 a 4 min walk).
/// When the page is mapped again its bytes are hashed against the kept hash as usual. Every mode logs, every 300
/// frames, the pages and textures it met and the frames they were in (to match a frame dump's flashes).
fn keep_unmapped_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_KEEP_UNMAPPED") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(count_only = mode == 2, "VICTORY_METAL_KEEP_UNMAPPED: uploaded pages of a texture that are unmapped now keep their data");
        }
        mode
    })
}
/// `VICTORY_METAL_KEEP_UNMAPPED`: pages and textures met since the last line, and the frames they were met in.
static UNMAPPED_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static UNMAPPED_FRAMES: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
static UNMAPPED_LINE: AtomicU64 = AtomicU64::new(0);

fn note_unmapped(pages: u32) {
    UNMAPPED_COUNTS[0].fetch_add(u64::from(pages), Ordering::Relaxed);
    UNMAPPED_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    let frame = crate::frame::current();
    let mut f = UNMAPPED_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, n)) = f.last_mut()
        && *at == frame
    {
        *n += pages;
    } else if f.len() < 400 {
        f.push((frame, pages));
    }
}

fn log_unmapped(frame: u64) {
    if keep_unmapped_mode() == 0 {
        return;
    }
    let last = UNMAPPED_LINE.load(Ordering::Relaxed);
    if frame < last + 300 || UNMAPPED_LINE.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let c: Vec<u64> = UNMAPPED_COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let frames = std::mem::take(&mut *UNMAPPED_FRAMES.lock().unwrap_or_else(|e| e.into_inner()));
    let list: Vec<String> = frames.iter().map(|(f, n)| format!("{f}:{n}")).collect();
    tracing::info!(
        "VICTORY_METAL_KEEP_UNMAPPED frame {frame}: uploaded texture pages found unmapped {} in {} textures ({}), in frames (frame:pages) {}",
        c[0],
        c[1],
        if keep_unmapped_mode() == 1 { "kept" } else { "counted only: uploaded as zeros" },
        list.join(" ")
    );
}

/// Title memory changed where the write watch may not see it, since the last
/// look: `(start, end, remapped)`.
static NOTICED: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());
static HAS_NOTICED: AtomicBool = AtomicBool::new(false);
/// Since the last line: looks, ranges noted, viewed untracked textures,
/// of them in a noted range, uploads queued, tracking retries.
static NOTICE_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static NOTICE_LINE: AtomicU64 = AtomicU64::new(0);
/// Ranges kept before they are merged, and after merging before they become
/// one span (every untracked texture in it is then queued).
const NOTICE_MERGE_AT: usize = 4096;
const NOTICE_SPAN_AT: usize = 2048;

/// Sorts and merges `ranges` in place (a merged range is a remap if any of
/// its parts was).
fn merge_noticed(ranges: &mut Vec<(usize, usize, bool)>) {
    ranges.sort_unstable_by_key(|r| r.0);
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(ranges.len());
    for &(a, b, remap) in ranges.iter() {
        match out.last_mut() {
            Some(last) if a <= last.1 => {
                last.1 = last.1.max(b);
                last.2 |= remap;
            }
            _ => out.push((a, b, remap)),
        }
    }
    *ranges = out;
}

/// The runtime remapped (`remapped`) or wrote `[at, at + len)` of title
/// memory where the write watch may not see it ([`untracked_notice_mode`]).
/// Called from the watch outside its lock; only notes the range.
pub(crate) fn note_title_changed(at: usize, len: usize, remapped: bool) {
    if len == 0 || untracked_notice_mode() == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut v = NOTICED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(last) = v.last_mut().filter(|l| at <= l.1 && l.0 <= end) {
        last.0 = last.0.min(at);
        last.1 = last.1.max(end);
        last.2 |= remapped;
    } else {
        v.push((at, end, remapped));
        if v.len() >= NOTICE_MERGE_AT {
            merge_noticed(&mut v);
            if v.len() >= NOTICE_SPAN_AT {
                let span = (v[0].0, v.iter().map(|r| r.1).max().unwrap_or(end), v.iter().any(|r| r.2));
                v.clear();
                v.push(span);
            }
        }
    }
    HAS_NOTICED.store(true, Ordering::Release);
}

/// Whether title memory changed where the watch may not see it since the
/// last look ([`untracked_notice_mode`]).
pub(crate) fn has_noticed() -> bool {
    HAS_NOTICED.load(Ordering::Acquire)
}

/// Queues for upload the viewed textures the watch does not track whose
/// memory changed in a range noted since the last look, and after a remap
/// lets their tracking be tried again (`2` back to `0`: attached at the next
/// take if all of the memory is now mapped). Before [`take_uploads`].
fn take_noticed(frame: u64) {
    let mode = untracked_notice_mode();
    if mode == 0 {
        return;
    }
    let mut ranges = if HAS_NOTICED.swap(false, Ordering::AcqRel) {
        std::mem::take(&mut *NOTICED.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        Vec::new()
    };
    merge_noticed(&mut ranges);
    let (mut untracked, mut hit, mut retried) = (0u64, Vec::new(), 0u64);
    {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        for t in viewed.iter().map(|e| &e.tex) {
            if t.target
                || t.tracked_state.load(Ordering::Relaxed) != 2
                || t.gpu_written.load(Ordering::Relaxed)
                || t.live_slots.load(Ordering::Relaxed) == 0
            {
                continue;
            }
            let Some(layout) = t.layout.as_ref() else { continue };
            untracked += 1;
            if ranges.is_empty() {
                continue;
            }
            let (start, end) = (t.memory, t.memory + layout.size as usize);
            let first = ranges.partition_point(|r| r.1 <= start);
            let mut over = ranges[first..].iter().take_while(|r| r.0 < end).peekable();
            if over.peek().is_none() {
                continue;
            }
            let remapped = over.any(|r| r.2);
            hit.push((t.clone(), remapped));
        }
    }
    let found = hit.len() as u64;
    if mode == 1 {
        for (t, remapped) in &hit {
            if *remapped
                && t.tracked_state.compare_exchange(2, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok()
            {
                retried += 1;
            }
            t.needs_mip_upload.store(true, Ordering::Release);
            queue_upload(t);
        }
    }
    NOTICE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    NOTICE_COUNTS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
    NOTICE_COUNTS[2].fetch_add(untracked, Ordering::Relaxed);
    NOTICE_COUNTS[3].fetch_add(found, Ordering::Relaxed);
    NOTICE_COUNTS[4].fetch_add(if mode == 1 { found } else { 0 }, Ordering::Relaxed);
    NOTICE_COUNTS[5].fetch_add(retried, Ordering::Relaxed);
    let last = NOTICE_LINE.load(Ordering::Relaxed);
    if frame >= last + 300 && NOTICE_LINE.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let frames = (if last == 0 { 300 } else { frame - last }) as f64;
        let looks = NOTICE_COUNTS[0].swap(0, Ordering::Relaxed).max(1) as f64;
        let c = |i: usize| NOTICE_COUNTS[i].swap(0, Ordering::Relaxed) as f64;
        let (ranges_n, untracked_n, found_n, queued_n, retried_n) = (c(1), c(2), c(3), c(4), c(5));
        tracing::info!(
            frame,
            looks = format_args!("{:.1}", looks / frames),
            ranges = format_args!("{:.1}", ranges_n / frames),
            untracked = format_args!("{:.1}", untracked_n / looks),
            hit = format_args!("{:.2}", found_n / frames),
            queued = format_args!("{:.2}", queued_n / frames),
            retried = format_args!("{:.2}", retried_n / frames),
            "VICTORY_METAL_UNTRACKED_NOTICE per frame: looks, changed ranges noted, viewed textures the watch does not track (a look), of them in a changed range, uploads queued, tracking retries"
        );
    }
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. A finer view queues another check even if the first
/// upload has started and has yet to finish staging the coarser view.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.card || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev {
        t.needs_mip_upload.store(true, Ordering::Release);
        queue_upload(t);
    }
}

/// Diagnostics ([`mip_census`]): a shader view of the title's on `t` has the
/// LOD clamp `clamp` (`ResourceMinLODClamp`, in the texture's own levels).
pub(crate) fn note_lod_clamp(t: &MetalTexture, clamp: f32) {
    let whole = if clamp.is_finite() && clamp > 0.0 { clamp.min(254.0) as u8 } else { 0 };
    t.last_clamp.store(whole, Ordering::Relaxed);
    t.least_clamp.fetch_min(whole, Ordering::Relaxed);
}

/// Diagnostics ([`mip_census`]): the description words of a shader view of the
/// title's on `t`.
pub(crate) fn note_view_words(t: &MetalTexture, words: &[u32; 10]) {

    for (cell, &word) in t.last_view.iter().zip(words) {
        cell.store(word, Ordering::Relaxed);
    }
}

/// A heap slot whose view of `t` starts at `level` (3: that or coarser) shows
/// it from now on (`shows`), or no longer.
pub(crate) fn note_slot_level(t: &MetalTexture, level: u8, shows: bool) {
    let cell = &t.slot_levels[usize::from(level.min(3))];
    if shows {
        cell.fetch_add(1, Ordering::Relaxed);
    } else {
        cell.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Diagnostics ([`mip_census`]): a view of the title's on `t` starts at
/// `level`; `None`: it has no description.
pub(crate) fn note_view_made(t: &MetalTexture, level: Option<u32>) {
    t.views_made[level.map_or(4, |level| level.min(3) as usize)].fetch_add(1, Ordering::Relaxed);
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed). A copy never uploaded is uploaded
/// before the next submission, and with `VICTORY_METAL_LATE_ENTRIES` also
/// one whose memory was written or went unwatched since its upload
/// ([`queue_upload`]). Whether the slot waits for an upload (always false
/// without that switch).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.card {
        return false;
    }
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    let first_slot = t.live_slots.fetch_add(1, Ordering::Relaxed) == 0;
    // Publish the new live slot to a concurrent refresh that unlists
    // this texture while deciding whether to detach its tracker.
    if t.listed.compare_exchange(true, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if !t.listed.load(Ordering::Relaxed) {
            viewed.push(ViewedEntry::new(t.clone()));
            // A second heap slot can skip this lock once the texture is
            // visible to a full refresh. Publishing first lets that slot's
            // submission miss the texture in both upload lists.
            t.listed.store(true, Ordering::Release);
        }
    }
    // A texture that was out of view may have changed while it was
    // untracked. Bring it current before falling back to periodic polling.
    if first_slot && t.tracked_state.load(Ordering::Acquire) == 2 {
        t.needs_mip_upload.store(true, Ordering::Release);
    }
    recheck_viewed(t);
    if crate::descriptor::metal::late_entries() {
        return queue_upload(t);
    }
    if !t.tried.load(Ordering::Acquire) || t.needs_mip_upload.load(Ordering::Acquire) {
        queue_upload(t);
    }
    false
}

/// `VICTORY_METAL_VIEW_HOLD`: whether `t` has an upload still to encode that a view now needs (never tried, or a
/// finer level asked for), and whether it is its first.
pub(crate) fn awaits_upload(t: &MetalTexture) -> (bool, bool) {
    if t.target || t.layout.is_none() || t.gpu_written.load(Ordering::Relaxed) {
        return (false, false);
    }
    let first = !t.tried.load(Ordering::Acquire);
    (first || t.needs_mip_upload.load(Ordering::Acquire), first)
}

/// Copies bound again mid-frame while their memory may have changed since
/// their upload, since the last [`take_stale_binds`].
static STALE_BINDS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_stale_binds() -> u64 {
    STALE_BINDS.swap(0, Ordering::Relaxed)
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target && !t.card {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Uploads newly bound textures and newly exposed mips queued by mid-frame
/// `sync_heaps`, including when an earlier submission used a coarser view.
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    take_noticed(frame);
    let mut work: Vec<DirtyWork> = Vec::new();
    take_queued(frame, &mut work);
    record_work(work, stream)
}

/// Takes the queued textures' dirty pages ([`take_uploads`]) into `work`.
/// With `VICTORY_METAL_LATE_ENTRIES` copies queued as stale ([`queue_upload`])
/// are taken too, and with `VICTORY_WATCH_BATCHES` all are taken together.
fn take_queued(frame: u64, work: &mut Vec<DirtyWork>) {
    let todo = take_uploads();
    let late = crate::descriptor::metal::late_entries();
    if late {
        let stale = todo
            .iter()
            .filter(|t| t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire) && !t.gpu_written.load(Ordering::Relaxed))
            .count();
        STALE_BINDS.fetch_add(stale as u64, Ordering::Relaxed);
    }
    if crate::watch::batches() && todo.len() >= 2 {
        let wanted: Vec<Arc<MetalTexture>> = todo
            .iter()
            .filter(|t| (late || !t.tried.load(Ordering::Relaxed) || t.needs_mip_upload.load(Ordering::Acquire)) && !t.gpu_written.load(Ordering::Relaxed))
            .cloned()
            .collect();
        take_dirty_together(wanted, frame, work);
        // A texture another upload still holds keeps its request.
        for t in &todo {
            if t.needs_mip_upload.load(Ordering::Acquire) {
                queue_upload(t);
            }
        }
    } else {
        for t in todo {
            let dw = if late && !t.gpu_written.load(Ordering::Relaxed) {
                let dw = t.take_dirty(frame);
                if dw.is_none() && t.needs_mip_upload.load(Ordering::Acquire) {
                    queue_upload(&t);
                }
                dw
            } else {
                t.take_requested(frame)
            };
            work.extend(dw);
        }
    }
}

/// `VICTORY_METAL_MIDFRAME_UPLOADS=1` (off by default; `count`: only counts
/// what it would upload): a submission after the frame's first also uploads
/// the viewed textures the write watch saw written since the last look
/// ([`refresh_midframe`]). Without it, what the title writes into a texture
/// after the frame's first submission reaches the GPU at the next frame's
/// first one, and a draw in between reads what the texture held before (in
/// a texture of its own never filled there: zeros, black): data the title
/// streams in and draws in the same frame (a long frame gives it time to)
/// shows a frame late.
fn midframe_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_MIDFRAME_UPLOADS") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                "VICTORY_METAL_MIDFRAME_UPLOADS: later submissions of a frame also upload viewed textures written since the last look"
            );
        }
        mode
    })
}

/// [`crate::watch::texture_marks`] when written viewed textures were last
/// looked for (a refresh, full or mid-frame).
static MIDFRAME_MARKS: AtomicU64 = AtomicU64::new(0);

/// Since the last line: mid-frame looks, viewed textures found written,
/// uploads made (requested ones included), bytes taken, frames.
static MIDFRAME_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MIDFRAME_LINE: AtomicU64 = AtomicU64::new(0);

/// Whether a later submission of a frame looks for written viewed textures
/// ([`midframe_mode`]): the watch marked a texture's tracker since the last
/// look.
pub(crate) fn midframe_due() -> bool {
    midframe_mode() != 0 && crate::watch::texture_marks() != MIDFRAME_MARKS.load(Ordering::Acquire)
}

/// A refresh is about to look at every viewed texture: marks from here on
/// are the next look's.
fn midframe_looked() {
    if midframe_mode() != 0 {
        MIDFRAME_MARKS.store(crate::watch::texture_marks(), Ordering::Release);
    }
}

/// [`refresh_untried`] and, of the viewed textures the write watch tracks,
/// those it saw written since the last look (each tracker's dirty bit: one
/// load each), taken as the frame's first refresh takes them.
pub(crate) fn refresh_midframe(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    midframe_looked();
    take_noticed(frame);
    let mut work: Vec<DirtyWork> = Vec::new();
    take_queued(frame, &mut work);
    let written: Vec<Arc<MetalTexture>> = {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        viewed
            .iter()
            .map(|e| &e.tex)
            .filter(|t| {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                t.tracked_state.load(Ordering::Relaxed) == 1
                    && bit != u32::MAX
                    && !crate::watch::clean_bit(Some(bit))
                    && t.tried.load(Ordering::Relaxed)
                    && t.live_slots.load(Ordering::Relaxed) > 0
                    && !t.gpu_written.load(Ordering::Relaxed)
            })
            .cloned()
            .collect()
    };
    let found = written.len() as u64;
    if midframe_mode() == 1 {
        for t in written {
            if let Some((tracked, tried, copy, zero, sum)) = t.take_dirty_inner(frame, true) {
                work.push(DirtyWork { tex: t, tracked, tried, copy, zero, sum });
            }
        }
    }
    let bytes: usize = work.iter().flat_map(|dw| dw.copy.iter()).map(|&(a, b)| b.saturating_sub(a)).sum();
    MIDFRAME_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    MIDFRAME_COUNTS[1].fetch_add(found, Ordering::Relaxed);
    MIDFRAME_COUNTS[2].fetch_add(work.len() as u64, Ordering::Relaxed);
    MIDFRAME_COUNTS[3].fetch_add(bytes as u64, Ordering::Relaxed);
    let last = MIDFRAME_LINE.load(Ordering::Relaxed);
    if frame >= last + 300 && MIDFRAME_LINE.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let frames = (if last == 0 { 300 } else { frame - last }) as f64;
        let c = |i: usize| MIDFRAME_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames;
        let (looks, found, uploads, bytes) = (c(0), c(1), c(2), c(3));
        tracing::info!(
            frame,
            looks = format_args!("{looks:.1}"),
            written = format_args!("{found:.2}"),
            uploads = format_args!("{uploads:.2}"),
            kib = format_args!("{:.1}", bytes / 1024.0),
            "VICTORY_METAL_MIDFRAME_UPLOADS per frame: later submissions that looked, viewed textures found written since the last look, uploads made, KiB taken"
        );
    }
    record_work(work, stream)
}

/// Detiles `work` into staging (on workers when there are two or more) and
/// records its uploads into `stream`; the staging memory to keep until the
/// GPU has run them.
fn record_work(work: Vec<DirtyWork>, stream: &mut Stream) -> Vec<Staging> {
    if work.is_empty() {
        return Vec::new();
    }
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    }
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    midframe_looked();
    take_noticed(frame);
    log_eager_mips(frame);
    log_view_recheck(frame);
    log_unmapped(frame);
    let requested = take_uploads();
    // `VICTORY_METAL_STREAM_TIMES=1` (`crate::stream_times`): scan, take, detile.
    let timed = crate::stream_times::on().then(std::time::Instant::now);
    let mut n_viewed = 0u64;
    let audit = texture_audit();
    let compact = viewed_scan();
    let sweep = !compact || frame.is_multiple_of(8) || TRACKERS_TAKEN.load(Ordering::Acquire) != TRACKERS_SWEPT.load(Ordering::Relaxed);
    let (todo, to_detach, audit_now): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && requested.is_empty() {
            return Vec::new();
        }
        n_viewed = viewed.len() as u64;
        let mut out = Vec::new();
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // `VICTORY_METAL_TEXTURE_AUDIT`: uploaded, tracked textures the watch calls clean.
        let mut audit_indices = Vec::new();
        let mut i = 0usize;
        while i < viewed.len() {
            let dead = viewed[i].tex.live_slots.load(Ordering::Relaxed) == 0
                || viewed[i].tex.gpu_written.load(Ordering::Relaxed);
            if dead {
                let t = viewed.swap_remove(i).tex;
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(ViewedEntry::new(t));
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            let e = &viewed[i];
            let t = &e.tex;
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => {
                    e.bit.store(u32::MAX, Ordering::Relaxed);
                    out.push(t.clone());
                }
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    e.bit.store(if tried { bit } else { u32::MAX }, Ordering::Relaxed);
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    } else if audit.is_some() {
                        audit_indices.push(i);
                    }
                }
                // mac (`VICTORY_FINAL_RANGES`): held from a final range, it is
                // looked at when the range is another or gone.
                FINAL => {
                    e.bit.store(u32::MAX, Ordering::Relaxed);
                    if !tried || t.final_stale() {
                        out.push(t.clone());
                    }
                }
                _ => {
                    e.bit.store(u32::MAX, Ordering::Relaxed);
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            for k in 0..CHECKS_PER_FRAME.min(untracked_indices.len()) {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        // Swaps above only moved later entries into the slot being looked at,
        // so the indices taken stay valid.
        let mut audit_now = Vec::new();
        if let Some((budget, _)) = audit
            && !audit_indices.is_empty()
            && !AUDIT_BUSY.load(Ordering::Acquire)
        {
            let start = AUDIT_NEXT.load(Ordering::Relaxed);
            let mut bytes = 0usize;
            let mut k = 0usize;
            while k < audit_indices.len() && bytes < budget {
                let t = &viewed[audit_indices[(start + k) % audit_indices.len()]].tex;
                bytes += t.layout.as_ref().map_or(0, |l| l.size as usize);
                audit_now.push(t.clone());
                k += 1;
            }
            AUDIT_NEXT.store((start + k) % audit_indices.len(), Ordering::Relaxed);
        }
        (out, detach, audit_now)
    } else {
        // Between sweeps: under the read lock, a texture no slot views is
        // left for the next sweep, and one whose kept bit is clean is not
        // read at all.
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && requested.is_empty() {
            return Vec::new();
        }
        n_viewed = viewed.len() as u64;
        let mut out = Vec::new();
        let mut untracked_indices = Vec::new();
        for (i, e) in viewed.iter().enumerate() {
            let kept = e.bit.load(Ordering::Relaxed);
            if kept != u32::MAX && crate::watch::clean_bit(Some(kept)) {
                continue;
            }
            let t = &e.tex;
            if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != kept {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                FINAL => {
                    if !tried || t.final_stale() {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            for k in 0..CHECKS_PER_FRAME.min(untracked_indices.len()) {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, Vec::new(), Vec::new())
    };
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // outside all descriptor/VIEWED locks so dead textures leave `GUARDS`.
    // `VICTORY_WATCH_BATCHES`: in one hold of the
    // guard lock (`Tracked::drop_many`).
    if crate::watch::batches() {
        let trackers: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        crate::watch::Tracked::drop_many(trackers);
    } else {
        for t in to_detach {
            t.detach_tracked();
        }
    }
    if compact && sweep {
        TRACKERS_SWEPT.store(TRACKERS_TAKEN.load(Ordering::Acquire), Ordering::Relaxed);
    }
    if let Some((_, fix)) = audit {
        audit_textures(audit_now, fix, frame);
    }
    let scanned = timed.map(|t0| (t0, std::time::Instant::now(), todo.len() as u64));
    // Phase 1 (single-threaded): attach trackers and take dirty pages without
    // spawning a multi-thread convoy on `watch::PROTECT_SYSCALL`. From
    // `VICTORY_WATCH_TAKE_MANY`: in shared holds of the
    // guard lock (`Tracked::take_many`), so hundreds of dirty textures that
    // share pages do not each take `GUARDS` for themselves.
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    // `VICTORY_METAL_TEXTURE_BATCH_TAKE=1`: the same, 16 textures a hold at a time.
    static BATCH_TAKES: OnceLock<bool> = OnceLock::new();
    if crate::watch::takes_together() && todo.len() >= 2 {
        take_dirty_together(todo, frame, &mut work);
    } else if *BATCH_TAKES.get_or_init(|| crate::switch::on("VICTORY_METAL_TEXTURE_BATCH_TAKE")) {
        let mut rest = todo;
        while !rest.is_empty() {
            let later = rest.split_off(rest.len().min(16));
            take_dirty_together(rest, frame, &mut work);
            rest = later;
        }
    } else {
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
    }
    // Keep requests that arrived before the scan found the texture in VIEWED.
    // Textures already claimed by the scan have no outstanding request.
    for t in requested {
        if let Some(dw) = t.take_requested(frame) {
            work.push(dw);
        }
    }
    let taken = scanned.map(|(t0, t1, listed)| {
        let bytes: usize = work.iter().flat_map(|dw| dw.copy.iter()).map(|&(a, b)| b.saturating_sub(a)).sum();
        (t0, t1, std::time::Instant::now(), listed, work.len() as u64, bytes as u64)
    });
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let stagings: Vec<Staging> = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated pixel count so large streamed
        // textures balance across workers instead of stacking on one core.
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = u64::from(dw.tex.width.max(1))
                    * u64::from(dw.tex.height.max(1))
                    * u64::from(dw.tex.depth_or_layers.max(1));
                (i, w)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    if let Some((t0, t1, t2, listed, with_work, bytes)) = taken {
        let us = |a: std::time::Instant, b: std::time::Instant| b.duration_since(a).as_micros() as u64;
        let t3 = std::time::Instant::now();
        crate::stream_times::refresh(us(t0, t1), us(t1, t2), us(t2, t3), n_viewed, listed, with_work, bytes);
    }
    stagings
}

/// [`MetalTexture::take_dirty`] of every texture of
/// `todo`, the tracked ones' pages taken together (`Tracked::take_many`); what
/// is to upload goes to `work`. A texture is marked uploading before its
/// pages are taken, so none taken has to be given back.
fn take_dirty_together(todo: Vec<Arc<MetalTexture>>, frame: u64, work: &mut Vec<DirtyWork>) {
    struct PendingTracked {
        tex: Arc<MetalTexture>,
        memory: usize,
        len: usize,
        tried: bool,
        mip_needed: bool,
    }
    let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
    // The textures to look at, with what was read of each before its tracker is made.
    let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
    for t in todo {
        if t.target || t.gpu_written.load(Ordering::Relaxed) {
            continue;
        }
        let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
        if prev_frame == frame && !t.needs_mip_upload.load(Ordering::Acquire) {
            continue;
        }
        let Some(layout) = t.layout.as_ref() else { continue };
        let (memory, len) = (t.memory, layout.size as usize);
        if len == 0 {
            continue;
        }
        let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
        let mips = t.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            continue;
        }
        let tried = t.tried.load(Ordering::Relaxed);
        // Marked before `needs_mip_upload` is cleared, as `take_dirty_inner` does ([`upload_unqueued`]).
        if !tried || t.needs_mip_upload.load(Ordering::Acquire) {
            t.taken.store(UPLOAD_EPOCH.load(Ordering::Acquire), Ordering::Release);
        }
        let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
        // mac (`VICTORY_FINAL_RANGES`): in a final range it has
        // no tracker and is taken once per generation.
        match t.final_look(layout, tried, mip_needed, frame) {
            FinalLook::No => {}
            FinalLook::Held => continue,
            FinalLook::Take(generation, copy, sum) => {
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                t.final_gen.store(generation, Ordering::Release);
                work.push(DirtyWork { tex: t, tracked: true, tried, copy, zero: Vec::new(), sum });
                continue;
            }
        }
        // mac: a view names a finer level than the tracker covers: it is
        // made again, wider (`VICTORY_METAL_TRACK_LEVELS`).
        if track_levels()
            && t.tracked_state.load(Ordering::Acquire) == 1
            && t.tracked_now(layout) > t.tracked_len.load(Ordering::Relaxed)
        {
            t.detach_tracked();
        }
        eligible.push((t, memory, len, tried, mip_needed));
    }
    // `VICTORY_WATCH_STRIPES`: the trackers of the
    // textures that have none yet are made in one hold of the guard lock.
    if crate::watch::tracks_together() {
        track_together(&eligible);
    }
    for (t, memory, len, tried, mip_needed) in eligible {
        if t.ensure_tracked() {
            if t.uploading.swap(true, Ordering::Acquire) {
                if mip_needed {
                    t.needs_mip_upload.store(true, Ordering::Release);
                }
                continue;
            }
            pending.push(PendingTracked { tex: t, memory, len, tried, mip_needed });
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && t.sum.load(Ordering::Relaxed) == sum {
                continue;
            }
            if t.uploading.swap(true, Ordering::Acquire) {
                if mip_needed {
                    t.needs_mip_upload.store(true, Ordering::Release);
                }
                continue;
            }
            work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
        }
    }
    if pending.is_empty() {
        return;
    }
    let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> = Vec::with_capacity(pending.len());
    for (idx, item) in pending.iter().enumerate() {
        let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
        let keep = match g.as_ref() {
            Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
            None => false,
        };
        if keep {
            active.push((idx, g));
        } else {
            drop(g);
            if item.mip_needed {
                item.tex.needs_mip_upload.store(true, Ordering::Release);
            }
            item.tex.uploading.store(false, Ordering::Release);
        }
    }
    let taken = {
        let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
            .iter()
            .filter_map(|(idx, g)| {
                let item = &pending[*idx];
                g.as_ref().map(|tr| (tr, item.memory, item.memory + item.len))
            })
            .collect();
        if crate::stream_times::on() && !reqs.is_empty() {
            crate::stream_times::texture_batch(reqs.len());
        }
        if reqs.is_empty() { Vec::new() } else { crate::watch::Tracked::take_many(&reqs) }
    };
    let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
    let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
    for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
        let Some(item) = slots[idx].take() else { continue };
        if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
            item.tex.uploading.store(false, Ordering::Release);
            continue;
        }
        work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
    }
}

/// [`MetalTexture::ensure_tracked`] for those of
/// `eligible` (a texture and its memory) that have no tracker yet, when
/// there are two or more: made together (`watch::track_many`), so the guard
/// lock is taken once for all. One that turns out not wholly trackable, or
/// that got a tracker meanwhile, gives its new one back.
fn track_together(eligible: &[(Arc<MetalTexture>, usize, usize, bool, bool)]) {
    let need: Vec<(&Arc<MetalTexture>, usize, usize)> = eligible
        .iter()
        .filter(|(t, ..)| t.tracked_state.load(Ordering::Acquire) == 0)
        .filter_map(|(t, memory, _, _, _)| Some((t, *memory, t.tracked_now(t.layout.as_ref()?))))
        .collect();
    if need.len() < 2 {
        return;
    }
    let reqs: Vec<(usize, usize, bool)> = need.iter().map(|&(_, memory, len)| (memory, len, true)).collect();
    let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
    for ((t, memory, len), made) in need.into_iter().zip(crate::watch::track_many(&reqs)) {
        let made = match made {
            Some(tr) if tr.untracked(memory, memory + len).is_empty() => Some(tr),
            Some(tr) => {
                surplus.push(tr);
                None
            }
            None => None,
        };
        let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if t.tracked_state.load(Ordering::Relaxed) != 0 {
            drop(g);
            surplus.extend(made);
            continue;
        }
        match made {
            Some(tr) => {
                t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                t.tracked_len.store(len, Ordering::Relaxed);
                *g = Some(tr);
                t.tracked_state.store(1, Ordering::Release);
            }
            None => {
                t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                t.tracked_state.store(2, Ordering::Release);
            }
        }
    }
    if !surplus.is_empty() {
        crate::watch::Tracked::drop_many(surplus);
    }
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
thread_local! {
    // One test deliberately fails a staging request. Isolate it from tests of
    // ordinary uploads running on another test thread.
    static TEST_DETILE_FAILS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39 | 40 | 41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc, None)
}

/// [`texture`] for a heap slot's view of it that starts at level `level`
/// ([`view_levels`]: the texture has that level and the coarser ones, and
/// may lack finer ones).
pub(crate) fn texture_viewed(resource: This, level: u32) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc, Some(level))
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    texture_as_viewed(resource, dxgi, None)
}

/// [`texture_as`] for a heap slot's view from level `level`, as
/// [`texture_viewed`] is to [`texture`].
pub(crate) fn texture_as_viewed(resource: This, dxgi: u32, level: Option<u32>) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    // Its own texture's format, as [`make`] chooses it: known without making
    // the texture, which a view that does not show it has no use for (and
    // which, made for no view, would be made whole and then again).
    let raw = pixel(&desc);
    let own = if raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1 { mtl::R32_UINT } else { raw };
    if raw == mtl::INVALID {
        return None;
    }
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own, wanted) {
        return texture_of(memory as usize, &desc, level);
    }
    // As before: a view in a format of another class has the memory's own
    // texture made first.
    texture_of(memory as usize, &desc, None)?;
    desc.format = dxgi;
    texture_of(memory as usize, &desc, level)
}

fn texture_of(memory: usize, desc: &ResourceDesc, want: Option<u32>) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let found = map.as_ref().and_then(|m| m.get(&key)).filter(|t| needed & !t.usage == 0 && !of_old_pool(t));
        if let Some(t) = found {
            let fit = refit(t, want);
            if let Fit::Remake(wanted) = fit {
                let t = t.clone();
                drop(map);
                return Some(resize(&t, key, memory, desc, want, wanted));
            }
            if matches!(fit, Fit::Defer) {
                DEFERRED.with(|d| d.set(true));
            }
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                note_taken_over(t, "a target or unordered resource at its memory");
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            if t.target && t.reset_orphan.load(Ordering::Relaxed) {
                t.reset_orphan.store(false, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    // mac (`VICTORY_METAL_ALIAS_SHARE`): one placed for a placement of the alias pool the title has given back is not
    // this resource's: it leaves the table ([`STALE`] keeps it while something holds it) and one is made below in
    // the heap of the pool as it is now.
    if map.get(&key).is_some_and(|t| of_old_pool(t))
        && let Some(old) = map.remove(&key)
    {
        old.evicted.store(true, Ordering::Release);
        super::poolheap::count(super::poolheap::REPLACED, 1);
        STALE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
    }
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 {
            // Another thread made it since the look above. One that wants
            // other levels of it has its slot looked at again ([`resize`]
            // takes this lock itself).
            if !matches!(refit(t, want), Fit::Keep) {
                DEFERRED.with(|d| d.set(true));
            }
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                note_taken_over(t, "a target or unordered resource at its memory");
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            if t.target && t.reset_orphan.load(Ordering::Relaxed) {
                t.reset_orphan.store(false, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        // mac: one made without shader write that now needs it
        // (`VICTORY_METAL_RT_COMPRESS`), counted and told at 1, 2, 4, ...
        if rt_compress() && needed & !t.usage & 2 != 0 && t.usage & 4 != 0 {
            let n = RT_REMADE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    width = t.width,
                    height = t.height,
                    format = t.format,
                    "metal: a render target is made again with shader write for a resource placed over it (VICTORY_METAL_RT_COMPRESS)"
                );
            }
        }
        more = t.usage;
    }
    // A texture first made for a view from a fine level is made as for a view
    // from level 3, and with the fine levels only when the view has stood for
    // [`FINER_FRAMES`] (the title's one-frame whole views, [`FINER_FRAMES`]).
    let first = more == 0 && !map.contains_key(&key);
    let provisional = first && view_levels() && want.is_some_and(|level| level < 3);
    let t = Arc::new(make(memory, desc, more, if provisional { Some(3) } else { want })?);
    if provisional && t.drop > t.floor.max(view_drop_unkept(t.kind, t.samples, t.usage, t.target, sized(&t), t.mips, want)) {
        t.finer_since.store(crate::frame::current(), Ordering::Relaxed);
        DEFERRED.with(|d| d.set(true));
        VIEW_PROVISIONAL.fetch_add(1, Ordering::Relaxed);
    }
    if t.drop > t.floor {
        VIEW_SMALL.fetch_add(1, Ordering::Relaxed);
    }
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
        old.evicted.store(true, Ordering::Release);
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // Heap slots made from it may still name it: kept.
        REMADE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
    } else if !t.target {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
        drop(by);
        if evict_stats() {
            note_made(&key);
        }
    }
    Some(t)
}

/// Whether `t` is placed in the alias pool's heap of a placement the title
/// has given back (`super::poolheap::stale`).
fn of_old_pool(t: &MetalTexture) -> bool {
    t.pool.as_ref().is_some_and(|p| super::poolheap::stale(p.1))
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `VICTORY_METAL_RT_COMPRESS=1` (off unless set; ported from
/// sahib453/WinMac, GPL-3.0-or-later): a render target not made for unordered
/// access is made without shader write. Metal fixes a texture's usage when it
/// is made and an Apple GPU compresses a render target losslessly only without
/// that usage; every target had it, in case a resource placed over the same
/// memory wrote it in a shader later. With the switch such a later resource has
/// the texture made again with shader write, its contents the title's to set,
/// as for any resource whose usage the texture lacks ([`RT_REMADE`] counts them).
fn rt_compress() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_RT_COMPRESS");
        if on {
            tracing::info!("VICTORY_METAL_RT_COMPRESS=1: render targets not made for unordered access get no shader write ahead of need");
        }
        on
    })
}

/// Textures made again because a later resource at their memory needed
/// shader write they were made without ([`rt_compress`]).
static RT_REMADE: AtomicU64 = AtomicU64::new(0);

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// What [`make`] asks Metal for, for a title texture of `desc` with `more`
/// usage than it needs: the format the texture is made in, samples, layers, the `MTLTextureType`, whether the
/// GPU writes it, and its `MTLTextureUsage`. Also what the alias pool's
/// layout sizes a target by (`super::poolheap`).
pub(super) struct Described {
    pub(super) format: u64,
    pub(super) samples: u32,
    pub(super) layers: u32,
    pub(super) kind: u64,
    pub(super) target: bool,
    pub(super) usage: u64,
}

pub(super) fn described(desc: &ResourceDesc, more: u64) -> Option<Described> {
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    // With `VICTORY_METAL_RT_COMPRESS=1` a target the title did not make for
    // unordered access gets no shader write ahead of need ([`rt_compress`]).
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && ((!rt_compress() && target) || desc.flags & UNORDERED != 0 || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    Some(Described { format, samples, layers, kind, target, usage })
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64, want: Option<u32>) -> Option<MetalTexture> {
    make_as(memory, desc, more, want, None)
}

/// mac (`VICTORY_MIPS_ON_CARD`): a mip handle's texture (`super::mipcard`),
/// of the levels of `desc` from `first` on. It has no title memory: nothing
/// is tracked, checked or uploaded from memory for it, no view rule or
/// `VICTORY_METAL_TEX_MIP_DROP` changes its levels, and it is in no table;
/// its bytes come by the handles' uploads and card copies alone.
pub(crate) fn for_handle(desc: &ResourceDesc, first: u32) -> Option<MetalTexture> {
    make_as(0, desc, 0, None, Some(first))
}

/// [`make`]; `card`: a mip handle's texture from that level ([`for_handle`]).
fn make_as(memory: usize, desc: &ResourceDesc, more: u64, want: Option<u32>, card: Option<u32>) -> Option<MetalTexture> {
    let m = super::metal()?;
    let Described { format, samples, layers, kind, target, usage } = described(desc, more)?;
    let layout =
        if target || card.is_some() { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let sized = layout.is_some() && desc.width.max(u64::from(desc.height)) >= 256;
    let (floor, drop) = match card {
        Some(first) => (first.min(mips - 1), first.min(mips - 1)),
        None => {
            let floor = mip_drop(memory, desc, kind, samples, more, target, mips);
            (floor, floor.max(view_drop(memory, kind, samples, usage, target, sized, mips, want)))
        }
    };
    let est_bytes = est_bytes >> (2 * drop);
    if !target {
        // mac (`VICTORY_METAL_GOVERNOR`): counted with the device's use until the governor's next look.
        super::governor::growing(est_bytes);
    }
    let args = TextureArgs {
        kind,
        format,
        width: (desc.width >> drop).max(1),
        height: u64::from(desc.height.max(1) >> drop).max(1),
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: u64::from(mips - drop),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    };
    // mac (`VICTORY_METAL_ALIAS_SHARE`): a target of the title's alias pool is placed in the pool's heap,
    // over the targets the title has share its pages (`super::poolheap`).
    let placed = if target && drop == 0 { super::poolheap::place(memory, &args) } else { None };
    let placed = placed.and_then(|(heap, offset, placement)| match m.placed_texture(heap.handle(), offset, &args) {
        Some(made) => Some((made, (heap, placement))),
        None => {
            super::poolheap::refused();
            None
        }
    });
    let (made, pool) = match placed {
        Some((made, pool)) => (made, Some(pool)),
        None => (m.texture(args)?, None),
    };
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        samples,
        target,
        card: card.is_some(),
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tracked_len: std::sync::atomic::AtomicUsize::new(0),
        final_gen: AtomicU64::new(0),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        upload_queued: AtomicBool::new(false),
        last_clamp: AtomicU8::new(u8::MAX),
        least_clamp: AtomicU8::new(u8::MAX),
        last_view: Default::default(),
        views_made: Default::default(),
        slot_levels: Default::default(),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        taken: AtomicU64::new(0),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        drop,
        floor,
        finer_since: AtomicU64::new(u64::MAX),
        next: Mutex::new(None),
        ready_since: AtomicU64::new(u64::MAX),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        evicted: AtomicBool::new(false),
        reset_orphan: AtomicBool::new(false),
        pool,
    })
}

/// `VICTORY_METAL_TEX_VIEW_LEVELS=1` (off unless set): a sampled texture is
/// made from the first level the title's views of it name, not whole.
///
/// The title views a streamed texture whose finest levels are not in memory
/// from the first level that is (a census of a 24 GB run: about 6,900 of
/// 28,000 sampled textures in heap slots, 5.8 of 7.0 GB as whole chains,
/// shown from level 3 or coarser only, and next to none shown from two
/// first levels at once). Mips lie smallest first, so the levels before a
/// view's first are past the end of what the title gave the texture, over
/// other textures' memory. Made whole, such a texture takes 64 times what
/// its views can show.
///
/// A view's levels are the title's whatever is left out ([`MetalTexture::view`]),
/// so a texture made from its views' first level shows what a whole one
/// would. When a view names a finer level than the texture has, a new one
/// is made with it ([`texture_of`]); when a view names a coarser first level
/// and no heap slot shows a finer one ([`note_slot_level`]), a smaller one
/// is. The old one lives while slots show it. Levels 3 and coarser count as
/// one (the slots' counts do), so at most three levels are left out for it.
/// mac: `VICTORY_METAL_TRACK_LEVELS=1` (off by default). A texture's
/// tracker covered its whole chain in title memory, `layout.size` bytes,
/// though no level finer than the first its views name (and none
/// `VICTORY_METAL_TEX_MIP_DROP` leaves out) is ever uploaded. The smaller a
/// level, the nearer the texture's start it lies, and of a streamed texture
/// The title has memory for the smaller ones only: what follows is another
/// texture's, or the title's own objects, and every write to those stopped
/// in a guard and marked this texture changed (60 to 90 write faults a
/// frame on pages four to five such trackers lay on). With the switch the
/// tracker covers the bytes of the levels that are uploaded
/// (`Layout::bytes_from`); when a view first names a finer level the
/// tracker is made again, wider, and with it everything it covers counts as
/// changed, as at its first making.
fn track_levels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_TRACK_LEVELS");
        if on {
            tracing::info!("VICTORY_METAL_TRACK_LEVELS=1: a texture's tracker covers the levels that are uploaded, not its whole chain");
        }
        on
    })
}

/// mac (`VICTORY_FINAL_RANGES`): a texture's `tracked_state`
/// while its bytes are held from a final range: no tracker, and no checksum
/// in turn as for untracked memory (2).
const FINAL: u8 = 3;

/// What the final ranges say of a texture at a look
/// ([`MetalTexture::final_look`]).
enum FinalLook {
    /// Not in a final range (or the switch is off): as ever.
    No,
    /// Held at its range's generation: nothing to do, nothing asked.
    Held,
    /// To take from title memory as of this generation: the ranges to count
    /// as changed (all its tracked bytes for a new generation, none for
    /// levels a view newly names) and, with the check, their checksum.
    Take(u64, Vec<(usize, usize)>, u64),
}

// Counts of the final ranges' looks since the last line.
const FINAL_ENTERED: usize = 0;
const FINAL_TRACKERS_GONE: usize = 1;
const FINAL_LEFT: usize = 2;
const FINAL_TAKEN: usize = 3;
const FINAL_LEVELS: usize = 4;
const FINAL_HELD: usize = 5;
const FINAL_CHECKED: usize = 6;
/// Since the start (the check: expected 0).
const FINAL_CHANGED: usize = 7;
static FINAL_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The final ranges' line for textures (`VICTORY_FINAL_RANGES`; nothing
/// without it), `frames` since the last.
pub(crate) fn finals_line(frames: f64) -> Option<String> {
    if !crate::finals::on() {
        return None;
    }
    let c: [u64; 8] = std::array::from_fn(|i| {
        if i == FINAL_CHANGED { FINAL_COUNTS[i].load(Ordering::Relaxed) } else { FINAL_COUNTS[i].swap(0, Ordering::Relaxed) }
    });
    let per = |i: usize| c[i] as f64 / frames;
    Some(format!(
        "final ranges (VICTORY_FINAL_RANGES), textures per frame: {:.2} came into a final range ({:.2} gave their tracker \
         up), {:.2} left one, {:.2} taken whole for a new generation, {:.2} for levels a view newly names, {:.0} looks \
         found one held; the check (VICTORY_FINAL_RANGES_CHECK): {:.1} checksums a frame, {} textures since the start \
         whose bytes changed while final (expected 0)",
        per(FINAL_ENTERED),
        per(FINAL_TRACKERS_GONE),
        per(FINAL_LEFT),
        per(FINAL_TAKEN),
        per(FINAL_LEVELS),
        per(FINAL_HELD),
        per(FINAL_CHECKED),
        c[FINAL_CHANGED],
    ))
}

/// What textures lie on in the title's stream pool
/// (`crate::streamed::census_line`).
#[derive(Default)]
pub(crate) struct PoolTextures {
    /// Textures the title fills (not targets) by where their memory is.
    pub(crate) in_a: usize,
    pub(crate) in_b: usize,
    pub(crate) outside: usize,
    /// The bytes in the windows their whole chains lie on (each byte once),
    /// and of those the bytes in final ranges.
    pub(crate) chain_bytes: u64,
    pub(crate) chain_final: u64,
    /// The same for the levels that are uploaded ([`tracked_bytes`]).
    pub(crate) level_bytes: u64,
    pub(crate) level_final: u64,
    /// Those in the windows that have a tracker, and those that lie wholly
    /// in one final range by the levels uploaded.
    pub(crate) tracked: usize,
    pub(crate) wholly_final: usize,
    /// The first bytes of those in the windows, at their window-B
    /// addresses, sorted.
    pub(crate) starts: Vec<usize>,
}

/// The union of `ranges` (sorted here): its bytes, and its bytes in final
/// ranges.
fn union_bytes(ranges: &mut Vec<(usize, usize)>) -> (u64, u64) {
    ranges.sort_unstable();
    let (mut bytes, mut finals) = (0u64, 0u64);
    let mut run: Option<(usize, usize)> = None;
    let mut close = |r: (usize, usize)| {
        bytes += (r.1 - r.0) as u64;
        finals += crate::finals::covered(r.0, r.1) as u64;
    };
    for &(a, b) in ranges.iter() {
        match run {
            Some((s, e)) if a <= e => run = Some((s, e.max(b))),
            Some(r) => {
                close(r);
                run = Some((a, b));
            }
            None => run = Some((a, b)),
        }
    }
    if let Some(r) = run {
        close(r);
    }
    (bytes, finals)
}

/// The census of textures in the pager's windows `w` (diagnostics, once a
/// report: it walks every texture).
pub(crate) fn pool_census(w: crate::streamed::Windows) -> PoolTextures {
    let mut out = PoolTextures::default();
    let textures: Vec<Arc<MetalTexture>> = {
        let g = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|m| m.values().cloned().collect()).unwrap_or_default()
    };
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let (mut chains, mut levels) = (Vec::new(), Vec::new());
    for t in textures {
        if t.target || t.gpu_written.load(Ordering::Relaxed) {
            continue;
        }
        let Some(layout) = t.layout.as_ref() else { continue };
        if !seen.insert(t.memory) {
            continue;
        }
        let in_window = |base: usize| t.memory >= base && t.memory - base < w.size;
        if in_window(w.gpu) {
            out.in_b += 1;
        } else if in_window(w.cpu) {
            out.in_a += 1;
        } else {
            out.outside += 1;
            continue;
        }
        let at = w.bound(t.memory);
        let end = (w.gpu + w.size).min(at + layout.size as usize);
        let level_end = end.min(at + t.tracked_now(layout));
        chains.push((at, end));
        levels.push((at, level_end));
        if matches!(t.tracked_state.load(Ordering::Relaxed), 1) {
            out.tracked += 1;
        }
        if crate::finals::covering(at, level_end).is_some() {
            out.wholly_final += 1;
        }
    }
    (out.chain_bytes, out.chain_final) = union_bytes(&mut chains);
    (out.level_bytes, out.level_final) = union_bytes(&mut levels);
    out.starts = chains.iter().map(|r| r.0).collect();
    out
}

/// The bytes from a texture's start its tracker is for: all of `layout`,
/// or with `narrow` those of the levels that are uploaded, from the finer
/// of the first level a view names (`viewed`; `u8::MAX`: none yet) and the
/// first one the texture has (`drop`).
fn tracked_bytes(layout: &victory_formats::texture::Layout, narrow: bool, viewed: u8, drop: u32, mips: u32) -> usize {
    if !narrow {
        return layout.size as usize;
    }
    let viewed = if viewed == u8::MAX || u32::from(viewed) >= mips { 0 } else { u32::from(viewed) };
    layout.bytes_from(viewed.max(drop)) as usize
}

fn view_levels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_TEX_VIEW_LEVELS");
        if on {
            tracing::info!("VICTORY_METAL_TEX_VIEW_LEVELS=1: sampled 2D textures are made from the first level their views name");
        }
        on
    })
}

/// Textures [`view_levels`] made smaller than whole at their first making,
/// made again with finer levels, and made again smaller.
static VIEW_SMALL: AtomicU64 = AtomicU64::new(0);
static VIEW_GROWN: AtomicU64 = AtomicU64::new(0);
static VIEW_SHRUNK: AtomicU64 = AtomicU64::new(0);
/// Textures first made without levels their first view named, until it has stood.
static VIEW_PROVISIONAL: AtomicU64 = AtomicU64::new(0);

/// How many of the finest levels a texture leaves out because no view names
/// them ([`view_levels`]): the first level `want` of the view it is made or
/// looked up for, at most 3, for a plain 2D texture of one slice that is
/// only sampled (`usage` without shader write or render target: one made
/// with more uses for another resource of its memory stays whole), of at
/// least 256 texels a side (`tiled` says so too: smaller ones are not worth
/// a second making) and whose memory no copy named a left-out level of; 0
/// otherwise.
#[allow(clippy::too_many_arguments)]
fn view_drop(memory: usize, kind: u64, samples: u32, usage: u64, target: bool, tiled: bool, mips: u32, want: Option<u32>) -> u32 {
    let plain = view_drop_unkept(kind, samples, usage, target, tiled, mips, want);
    if plain == 0 || KEEP_MIPS.lock().unwrap_or_else(|e| e.into_inner()).contains(&memory) {
        return 0;
    }
    plain
}

/// [`view_drop`] but for the memory a copy named a left-out level of: no lock.
fn view_drop_unkept(kind: u64, samples: u32, usage: u64, target: bool, tiled: bool, mips: u32, want: Option<u32>) -> u32 {
    if !view_levels() {
        return 0;
    }
    view_drop_rule(kind, samples, usage, target, tiled, mips, want)
}

/// [`view_drop_unkept`] with the switch on.
fn view_drop_rule(kind: u64, samples: u32, usage: u64, target: bool, tiled: bool, mips: u32, want: Option<u32>) -> u32 {
    let Some(want) = want else { return 0 };
    if want == 0 || target || usage & 6 != 0 || samples != 1 || kind != kind::TWO || !tiled {
        return 0;
    }
    want.min(3).min(mips.saturating_sub(1))
}

/// What a lookup of `t` for a view from level `want` does with it.
enum Fit {
    /// It is as the view wants it, or stays as it is.
    Keep,
    /// The view names a finer level than it has, but not for long enough yet:
    /// it stays, and the slot is looked at again ([`take_deferred`]).
    Defer,
    /// Made again leaving out this many levels.
    Remake(u32),
}

/// The frames a view from a finer level than its texture has must stand
/// before the texture is made again with that level, and the frames after
/// which an unanswered asking counts as a new one.
///
/// The title shows a streamed texture whole for one frame each time it makes
/// its view again, and from the levels it has from the next frame on (a
/// trace of one 1024x1024 texture: levels 0 to 8 in frame 1502, 3 to 8 in
/// 1503; 0 to 8 in 1680, 3 to 8 in 1681). Made whole for that one frame, the
/// texture cost its whole chain's detiling and upload each time.
const FINER_FRAMES: u64 = 2;
const FINER_STALE: u64 = 12;

/// Whether `t` may be sized by its views at all ([`view_drop`]'s rule but for
/// the memory a copy named).
fn sized(t: &MetalTexture) -> bool {
    t.layout.is_some() && t.width.max(t.height) >= 256
}

/// What `t` does for a view from level `want`: nothing where it has the
/// levels the view wants and no fewer than it may; made again with a finer
/// level once a view has asked for one for [`FINER_FRAMES`]; made again
/// smaller when the view starts at a coarser level and no heap slot shows it
/// from a level it would lose.
fn refit(t: &MetalTexture, want: Option<u32>) -> Fit {
    if !view_levels() || want.is_none() || t.gpu_written.load(Ordering::Relaxed) {
        return Fit::Keep;
    }
    // Most lookups find the texture as its views want it: without the lock.
    if t.floor.max(view_drop_unkept(t.kind, t.samples, t.usage, t.target, sized(t), t.mips, want)) == t.drop {
        return Fit::Keep;
    }
    let wanted = t.floor.max(view_drop(t.memory, t.kind, t.samples, t.usage, t.target, sized(t), t.mips, want));
    if wanted == t.drop {
        return Fit::Keep;
    }
    if wanted > t.drop {
        return if t.slot_levels.iter().take(wanted as usize).any(|n| n.load(Ordering::Relaxed) != 0) { Fit::Keep } else { Fit::Remake(wanted) };
    }
    let now = crate::frame::current();
    let since = t.finer_since.load(Ordering::Relaxed);
    if since == u64::MAX || now.saturating_sub(since) > FINER_STALE {
        t.finer_since.store(now, Ordering::Relaxed);
        return Fit::Defer;
    }
    if now.saturating_sub(since) < FINER_FRAMES { Fit::Defer } else { Fit::Remake(wanted) }
}

/// When a texture made in another's place may be shown by heap slots: once
/// the GPU has run the work of the frame its upload was found recorded in
/// (`crate::metal::memory::finished_frame`).
///
/// A heap's entries are memory the GPU reads when a list runs, and the GPU
/// runs frames behind: lists submitted before a slot is written run after
/// it. A slot given a texture just made shows those lists memory nothing was
/// uploaded to yet, since the upload is submitted behind them. Played with
/// the first form of the switch, which changed textures at once, the picture
/// was garbled throughout; with the change put off 2 frames after the upload
/// was recorded, only for a second where the player moved (the GPU was more
/// than 2 frames behind). So the texture of other levels is made and
/// uploaded while the slots go on showing the one there is, and takes its
/// place when every list that could run before its upload has run.
/// The frames after which a texture made to take another's place and not
/// taken (no view asks for it any more) is given up.
const PREPARED_FRAMES: u64 = 60;

/// Textures being made ready to take another's place: the one in place, the
/// one to come (held as a heap slot holds one, so that it is uploaded and
/// kept up to date), the frame it was made in and the frame it took the place.
static PREPARED: Mutex<Vec<(Arc<MetalTexture>, Arc<MetalTexture>, u64, Option<u64>)>> = Mutex::new(Vec::new());
/// Textures given up before they took a place.
static VIEW_GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// `t`, the texture of `key` in place, is to leave out `wanted` levels for a
/// view from level `want` ([`Fit::Remake`]): the one that does is made and
/// uploaded first, and takes `t`'s place once the GPU has run its upload.
/// Until then `t` is what the view gets (with the levels it
/// has), and the slot is looked at again ([`take_deferred`]).
fn resize(t: &Arc<MetalTexture>, key: (MemoryKey, u64), memory: usize, desc: &ResourceDesc, want: Option<u32>, wanted: u32) -> Arc<MetalTexture> {
    let now = crate::frame::current();
    let mut next = t.next.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = next.as_ref().filter(|n| n.drop == wanted) {
        if n.tried.load(Ordering::Acquire) {
            let since = n.ready_since.load(Ordering::Relaxed);
            if since == u64::MAX {
                n.ready_since.store(now, Ordering::Relaxed);
            } else if super::memory::finished_frame() >= since {
                let n = n.clone();
                let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
                if let Some(m) = map.as_mut()
                    && m.get(&key).is_some_and(|current| Arc::ptr_eq(current, t))
                {
                    m.insert(key, n.clone());
                    t.evicted.store(true, Ordering::Release);
                    drop(map);
                    *next = None;
                    let count = if n.drop < t.drop { &VIEW_GROWN } else { &VIEW_SHRUNK };
                    count.fetch_add(1, Ordering::Relaxed);
                    let mut prepared = PREPARED.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = prepared.iter_mut().find(|entry| Arc::ptr_eq(&entry.1, &n)) {
                        entry.3 = Some(now);
                    }
                    return n;
                }
            }
        }
        DEFERRED.with(|d| d.set(true));
        return t.clone();
    }
    // None being made, or one for other levels than are wanted now, which
    // [`tidy_prepared`] gives up.
    *next = None;
    let Some(n) = make(memory, desc, 0, want).map(Arc::new) else { return t.clone() };
    if n.drop != wanted {
        return t.clone();
    }
    add_slot(&n);
    *next = Some(n.clone());
    PREPARED.lock().unwrap_or_else(|e| e.into_inner()).push((t.clone(), n, now, None));
    DEFERRED.with(|d| d.set(true));
    t.clone()
}

/// Once a frame: lets go of the textures [`resize`] made that took their
/// place a frame ago (their heap slots hold them now), and of those no view
/// asked for in [`PREPARED_FRAMES`].
fn tidy_prepared(frame: u64) {
    // A copy first: `resize` takes a texture's `next` and then this list, so
    // no `next` is taken with the list held.
    let entries = {
        let prepared = PREPARED.lock().unwrap_or_else(|e| e.into_inner());
        if prepared.is_empty() {
            return;
        }
        prepared.clone()
    };
    let mut done = Vec::new();
    for (old, new, made, taken) in entries {
        let keep = match taken {
            Some(at) => frame <= at + 1,
            None => {
                // Still the one its texture waits for, and not for too long.
                let mut next = old.next.lock().unwrap_or_else(|e| e.into_inner());
                let waited = next.as_ref().is_some_and(|n| Arc::ptr_eq(n, &new));
                let keep = waited && frame.saturating_sub(made) <= PREPARED_FRAMES;
                if waited && !keep {
                    *next = None;
                }
                keep
            }
        };
        if !keep {
            if taken.is_none() {
                VIEW_GIVEN_UP.fetch_add(1, Ordering::Relaxed);
            }
            done.push(new);
        }
    }
    if done.is_empty() {
        return;
    }
    PREPARED.lock().unwrap_or_else(|e| e.into_inner()).retain(|entry| !done.iter().any(|new| Arc::ptr_eq(new, &entry.1)));
    for new in done {
        remove_slot(&new);
    }
}

thread_local! {
    /// Set by a lookup for a view that left the texture without a level the
    /// view names ([`Fit::Defer`], or a texture first made for such a view).
    static DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a lookup for a view on this thread, since the last call, gave a
/// texture that lacks a level the view names for now: the caller has the
/// heap slot looked at again, until the texture has it or the view has gone.
pub(crate) fn take_deferred() -> bool {
    DEFERRED.with(|d| d.replace(false))
}

/// How many of the finest mip levels a new texture leaves out: 0 unless
/// `VICTORY_METAL_TEX_MIP_DROP=<n>` is set and the texture is a plain sampled
/// 2D one of at least 1024 texels with at least 4 levels left after the drop.
/// Each level dropped takes 3/4 of its memory.
fn mip_drop(memory: usize, desc: &ResourceDesc, kind: u64, samples: u32, more: u64, target: bool, mips: u32) -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("VICTORY_METAL_TEX_MIP_DROP").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(3));
    if n == 0 || target || more != 0 || samples != 1 || !matches!(kind, kind::TWO | kind::TWO_ARRAY) {
        return 0;
    }
    if desc.width.max(u64::from(desc.height)) < 1024 {
        return 0;
    }
    if KEEP_MIPS.lock().unwrap_or_else(|e| e.into_inner()).contains(&memory) {
        return 0;
    }
    n.min(mips.saturating_sub(4))
}

/// Memory whose texture a GPU copy named a level of that `MIP_DROP` left out
/// (water and other textures the title copies between): made again with
/// every level.
static KEEP_MIPS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Called when a copy names a level `t` leaves out: `t`'s memory keeps all its
/// levels from now on, and `t` is dropped so the next use makes it whole.
pub(crate) fn keep_all_mips(t: &MetalTexture) {
    let fresh = KEEP_MIPS.lock().unwrap_or_else(|e| e.into_inner()).insert(t.memory);
    if fresh {
        tracing::info!(memory = format_args!("{:#x}", t.memory), width = t.width, height = t.height, drop = t.drop, "metal: texture made again with every mip level (a copy named a left-out level)");
        forget_at(t.memory as u64);
    }
}

impl MetalTexture {
    /// Out of `TEXTURES`: a kept entry of a view of it is not used again.
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    /// A slot names it in frame `frame` (as [`add_slot`] notes).
    pub(crate) fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) != frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    note_taken_over(t, "unordered-access view");
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    note_taken_over(t, "render pass target");
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Standard pooled staging chunk size (8 MiB) and maximum chunks retained
/// in the free pool (256 MiB across parallel detile workers). Chunks are
/// suballocated from Metal's shared `buf_heaps` (`make_buffer`), avoiding
/// per-upload `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 8 << 20;
const MAX_POOLED_CHUNKS: usize = 32;

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
/// [`stage`]'s chunks: late entries take a few KiB a submission, and an
/// 8 MiB chunk each would empty the pool into new buffers.
const SMALL_CHUNK_BYTES: usize = 64 << 10;
const MAX_POOLED_SMALL: usize = 256;
static FREE_SMALL: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// The free pool chunks of `len` bytes return to, and its size limit.
fn pool(len: usize) -> Option<(&'static Mutex<Vec<RawChunk>>, usize)> {
    match len {
        CHUNK_BYTES => Some((&FREE_CHUNKS, MAX_POOLED_CHUNKS)),
        SMALL_CHUNK_BYTES => Some((&FREE_SMALL, MAX_POOLED_SMALL)),
        _ => None,
    }
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        Self::sized(if min_bytes <= CHUNK_BYTES { CHUNK_BYTES } else { min_bytes.next_multiple_of(1 << 16) })
    }

    fn sized(size: usize) -> Option<Self> {
        if let Some((free, _)) = pool(size)
            && let Some(raw) = free.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(Self { raw: Some(raw) });
        }
        let m = super::metal()?;
        if let Some(b) = m.new_buffer(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if let Some((free, max)) = pool(raw.len) {
            let mut pool = free.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
    #[cfg(test)]
    fail_after: Option<usize>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        #[cfg(test)]
        if let Some(left) = self.fail_after {
            self.fail_after = left.checked_sub(1);
            if left == 0 {
                return None;
            }
        }
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take() {
            if used > 0 {
                self.done.push(chunk);
            }
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done, _late: None })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
    /// Late entries the GPU writes from it (`VICTORY_METAL_LATE_ENTRIES`).
    _late: Option<crate::descriptor::metal::Published>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `bytes` of staging memory for the GPU to read from.
pub(crate) fn stage(bytes: usize) -> Option<(Handle, *mut u8, Staging)> {
    let chunk = StagingChunk::sized(bytes.max(1).next_multiple_of(SMALL_CHUNK_BYTES))?;
    let raw = chunk.raw();
    let (handle, at) = (raw.handle, raw.at);
    Some((handle, at, Staging { _chunks: vec![chunk], _late: None }))
}

impl Staging {
    /// Keeps `late` until the GPU ran what reads this memory.
    pub(crate) fn keep(&mut self, late: crate::descriptor::metal::Published) {
        self._late = Some(late);
    }
}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &victory_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use victory_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// `VICTORY_METAL_CLEAN_VERIFY=1` (or `alternate`:
/// 30-second off, on, on, off blocks from the first present): a dirty page
/// last seen all zero is compared with zeros before it is hashed, and a
/// recheck that finds no page changed, with every viewed subresource
/// uploaded once, returns before planning uploads.
static VERIFY_FAST: AtomicBool = AtomicBool::new(false);
static ZERO_PAGE_HITS: AtomicU64 = AtomicU64::new(0);
static CLEAN_PLAN_SKIPS: AtomicU64 = AtomicU64::new(0);
/// 0 off, 1 on, 2 alternating; and the first present's time.
static VERIFY_MODE: OnceLock<(u8, std::time::Instant)> = OnceLock::new();

/// Whether `VICTORY_METAL_CLEAN_VERIFY` is set (known from the first present).
pub(crate) fn clean_verify_set() -> bool {
    VERIFY_MODE.get().is_some_and(|&(mode, _)| mode != 0)
}

/// Sets the mode for the next frame ([`VERIFY_FAST`]) and says the one
/// just done; `None` without `VICTORY_METAL_CLEAN_VERIFY`.
pub(crate) fn advance_verify_mode(now: std::time::Instant) -> Option<bool> {
    let &(mode, start) = VERIFY_MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_CLEAN_VERIFY").as_deref() {
            Ok("1") => 1,
            Ok("alternate") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(mode, "VICTORY_METAL_CLEAN_VERIFY: zero pages compared before hashing, clean rechecks skip the upload plan (2: alternating 30 s blocks)");
        }
        (mode, now)
    });
    if mode == 0 {
        return None;
    }
    let next = mode == 1 || matches!(now.duration_since(start).as_secs() / 30 % 4, 1 | 2);
    Some(VERIFY_FAST.swap(next, Ordering::Relaxed))
}

/// Zero pages found by comparison, and upload plans skipped, since the last call.
pub(crate) fn take_verify_hits() -> (u64, u64) {
    (ZERO_PAGE_HITS.swap(0, Ordering::Relaxed), CLEAN_PLAN_SKIPS.swap(0, Ordering::Relaxed))
}

/// [`hash_bytes`] of a page whose last hash was `previous`: with `fast`, a
/// page last all zero that still is gives `1` without hashing.
#[inline]
fn verify_page_hash(bytes: &[u8], previous: u64, fast: bool, hits: &mut u64) -> u64 {
    static ZERO: [u8; crate::watch::PAGE] = [0; crate::watch::PAGE];
    if fast && previous == 1 && ZERO.get(..bytes.len()) == Some(bytes) {
        *hits += 1;
        return 1;
    }
    hash_bytes(bytes)
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 4)` (never a sentinel).
fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0xaf63_dc4c_8601_ec8cu64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut h3 = 0x517c_c1b7_2722_0a95u64;
    let mut nz = 0u64;
    let mut blocks = bytes.chunks_exact(32);
    for b in &mut blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        nz |= w0 | w1 | w2 | w3;
        h0 = (h0 ^ w0).wrapping_mul(PRIME);
        h1 = (h1 ^ w1).wrapping_mul(PRIME);
        h2 = (h2 ^ w2).wrapping_mul(PRIME);
        h3 = (h3 ^ w3).wrapping_mul(PRIME);
    }
    let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME) ^ h2.rotate_left(31)).wrapping_mul(PRIME) ^ h3.rotate_left(47);
    let mut tail = blocks.remainder().chunks_exact(8);
    for c in &mut tail {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in tail.remainder() {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        crate::host::copy_mapped(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, false);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            crate::host::copy_mapped(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, false);
            cursor = end;
        }
    }
}

/// Whether page slice `[olo, ohi)` has at least one intersecting active
/// subresource (past `drop_mips`) and every intersecting active subresource has
/// already been hashed (`hashes[sub] != 0`) and did not fail in this pass.
/// Prevents certifying a page that still shares space with an un-uploaded or
/// failed subresource (such as a fine mip hidden by `min_viewed_mip`).
fn page_ready_for_hash(
    olo: usize,
    ohi: usize,
    sub_count: usize,
    mips: u32,
    drop_mips: u32,
    hashes: &[u64],
    failed_subs: &[usize],
    span: impl Fn(usize) -> (usize, usize),
) -> bool {
    if mips == 0 || olo >= ohi {
        return false;
    }
    let mut any = false;
    for sub in 0..sub_count {
        if sub as u32 % mips < drop_mips {
            continue;
        }
        let (sa, sb) = span(sub);
        if olo < sb && sa < ohi {
            any = true;
            if hashes.get(sub).copied().unwrap_or(0) == 0 || failed_subs.contains(&sub) {
                return false;
            }
        }
    }
    any
}

/// Copies any sub-ranges of `[olo, ohi)` not already read in `read_spans` from
/// title memory into `tiled`, preserving already-read bytes untouched so a
/// concurrent title write cannot hide behind the recorded page hash.
fn fill_uncovered_page_bytes(
    tiled: &mut [u8],
    memory: usize,
    olo: usize,
    ohi: usize,
    read_spans: &[(usize, usize)],
) {
    if olo >= ohi || read_spans.iter().any(|&(ra, rb)| ra <= olo && ohi <= rb) {
        return;
    }
    let mut stack = [(0usize, 0usize); 16];
    let mut len = 0usize;
    let mut heap: Vec<(usize, usize)> = Vec::new();
    for &(ra, rb) in read_spans {
        let a = ra.max(olo);
        let b = rb.min(ohi);
        if a < b {
            if heap.is_empty() && len < stack.len() {
                stack[len] = (a, b);
                len += 1;
            } else {
                if heap.is_empty() {
                    heap.extend_from_slice(&stack[..len]);
                }
                heap.push((a, b));
            }
        }
    }
    let spans: &mut [(usize, usize)] = if heap.is_empty() { &mut stack[..len] } else { &mut heap };
    spans.sort_unstable_by_key(|&(a, _)| a);
    let mut cur = olo;
    for &(a, b) in spans.iter() {
        if a > cur {
            crate::host::copy_mapped(tiled[cur..a].as_mut_ptr(), (memory + cur) as *const u8, a - cur, false);
        }
        cur = cur.max(b);
    }
    if cur < ohi {
        crate::host::copy_mapped(tiled[cur..ohi].as_mut_ptr(), (memory + cur) as *const u8, ohi - cur, false);
    }
}

fn retry_texture_staging() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_RETRY_TEXTURE_STAGING"))
}

/// `VICTORY_METAL_COPY_SUBS=1` (off by default): a copy into a texture fed
/// from title memory takes only the subresource it writes from the title
/// ([`MetalTexture::gpu_wrote_sub`]) instead of the whole texture for good.
fn copy_subs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_COPY_SUBS"))
}

/// The largest subresource [`MetalTexture::gpu_wrote_sub`] hashes.
const COPY_SUB_BYTES: usize = 4 << 20;

fn zero_unmapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_ZERO_UNMAPPED"))
}

fn full_texture_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_FULL_TEXTURE_CHECK") || zero_unmapped())
}

/// `VICTORY_METAL_TEXTURE_AUDIT=<MiB>[,fix]` (off by default): each frame,
/// up to that many MiB of viewed textures the write watch calls clean
/// (uploaded, nothing written since) are read back from title memory on a
/// worker and compared, page by page, with the hashes of what was uploaded.
/// A page that differs changed where the watch did not see it (the GPU
/// writing title memory through a buffer view, a mapping change it missed):
/// reported (the first 300, then counts every 300 frames), and with `fix`
/// handed back to the texture's tracker, so the next refresh uploads it.
/// It also reports textures fed from title memory that the GPU takes over
/// (`gpu_written`): from then on nothing the title writes there is uploaded.
fn texture_audit() -> Option<(usize, bool)> {
    static SET: OnceLock<Option<(usize, bool)>> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("VICTORY_METAL_TEXTURE_AUDIT").ok()?;
        let mut parts = v.split(',').map(str::trim);
        let mib: usize = parts.next()?.parse().ok().filter(|&m: &usize| m > 0)?;
        let fix = parts.any(|p| p == "fix");
        tracing::info!(mib, fix, "VICTORY_METAL_TEXTURE_AUDIT: clean viewed textures compared with title memory, this many MiB a frame");
        Some((mib << 20, fix))
    })
}

/// Where the next audit starts among the clean viewed textures, whether one
/// is still running on its worker, and its counts: textures and bytes read,
/// textures and pages found stale, reports made.
static AUDIT_NEXT: AtomicUsize = AtomicUsize::new(0);
static AUDIT_BUSY: AtomicBool = AtomicBool::new(false);
static AUDIT_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Compares `textures` with title memory on a worker (one audit at a time).
fn audit_textures(textures: Vec<Arc<MetalTexture>>, fix: bool, frame: u64) {
    if frame.is_multiple_of(300) {
        let c = |i: usize| AUDIT_COUNTS[i].load(Ordering::Relaxed);
        tracing::info!(
            frame,
            textures = c(0),
            mib = c(1) >> 20,
            stale_textures = c(2),
            stale_pages = c(3),
            taken_over = TAKEN_OVER.load(Ordering::Relaxed),
            "metal: texture audit so far"
        );
    }
    if textures.is_empty() || AUDIT_BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    rayon::spawn(move || {
        let mut scratch = Vec::new();
        for t in &textures {
            if t.target || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let Some((stale, compared, bytes)) = t.stale_pages(&mut scratch) else {
                continue;
            };
            AUDIT_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            AUDIT_COUNTS[1].fetch_add(bytes as u64, Ordering::Relaxed);
            if stale.is_empty() {
                continue;
            }
            // A write since the scan is the watch's to report: the next
            // refresh takes it anyway.
            let guard = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let Some(tracker) = guard.as_ref().filter(|tr| tr.clean()) else {
                continue;
            };
            if fix {
                tracker.retry(&stale);
            }
            drop(guard);
            let pages: usize = stale.iter().map(|&(a, b)| (b - a).div_ceil(crate::watch::PAGE)).sum();
            AUDIT_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            AUDIT_COUNTS[3].fetch_add(pages as u64, Ordering::Relaxed);
            if AUDIT_COUNTS[4].fetch_add(1, Ordering::Relaxed) < 300 {
                tracing::info!(
                    memory = format_args!("{:#x}", t.memory),
                    first = format_args!("{:#x}", stale[0].0),
                    format = t.format,
                    console_format = t.console_format,
                    width = t.width,
                    height = t.height,
                    layers = t.depth_or_layers,
                    mips = t.mips,
                    stale_pages = pages,
                    runs = stale.len(),
                    compared,
                    idle_frames = frame.saturating_sub(t.last_used.load(Ordering::Relaxed)),
                    fix,
                    "metal: texture memory changed where the write watch did not see it"
                );
            }
        }
        AUDIT_BUSY.store(false, Ordering::Release);
    });
}

/// Textures fed from title memory the GPU took over (`gpu_written`).
static TAKEN_OVER: AtomicU64 = AtomicU64::new(0);

/// Reports (with `VICTORY_METAL_TEXTURE_AUDIT`) a texture uploaded from
/// title memory that the GPU now writes (`why`): nothing the title writes
/// into that memory is uploaded from here on.
fn note_taken_over(t: &MetalTexture, why: &'static str) {
    if texture_audit().is_none() || t.target || !t.tried.load(Ordering::Relaxed) || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let n = TAKEN_OVER.fetch_add(1, Ordering::Relaxed);
    if n < 200 || n.is_power_of_two() {
        tracing::info!(
            n,
            why,
            memory = format_args!("{:#x}", t.memory),
            format = t.format,
            width = t.width,
            height = t.height,
            layers = t.depth_or_layers,
            mips = t.mips,
            live_slots = t.live_slots.load(Ordering::Relaxed),
            "metal: a texture fed from title memory is now written by the GPU"
        );
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

impl MetalTexture {
    /// Match the ID read from a bound slot to an owned texture or its view.
    /// An already-created writable twin may own that view instead.
    pub(crate) fn framegen_view(self: &Arc<Self>, id: u64) -> Option<super::gamemv::Source> {
        self.framegen_own_view(id).or_else(|| {
            self.twin.get()?.as_ref()?.planes.iter().find_map(|t| t.framegen_own_view(id))
        })
    }

    fn framegen_own_view(self: &Arc<Self>, id: u64) -> Option<super::gamemv::Source> {
        if self.samples != 1 { return None; }
        let (handle, format, kind, level) = if id == self.resource_id {
            (self.handle, self.format, self.kind, self.drop)
        } else {
            let views = self.views.read().unwrap_or_else(|e| e.into_inner());
            let (key, view) = views.iter().find(|(_, view)| view.resource_id == id)?;
            (view.handle, key.0, key.1, key.2 + self.drop)
        };
        (kind == kind::TWO).then(|| super::gamemv::Source { owner: self.clone(), handle, format,
            width: self.width.checked_shr(level).unwrap_or(0).max(1), height: self.height.checked_shr(level).unwrap_or(0).max(1) })
    }

    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        // The title's levels `[level, level + levels)` as ours, never empty.
        let (level, levels) = if self.drop == 0 {
            (level, levels)
        } else {
            let (first, end) = (level.max(self.drop) - self.drop, (level + levels).max(self.drop + 1) - self.drop);
            (first, end - first)
        };
        let key = (format, kind, level, levels, slice, slices, swizzle);
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips - self.drop
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(level),
            levels: u64::from(levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        samples: 1,
                        target: true,
                        card: false,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tracked_len: std::sync::atomic::AtomicUsize::new(0),
                        final_gen: AtomicU64::new(0),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        upload_queued: AtomicBool::new(false),
                        last_clamp: AtomicU8::new(u8::MAX),
                        least_clamp: AtomicU8::new(u8::MAX),
                        last_view: Default::default(),
                        views_made: Default::default(),
                        slot_levels: Default::default(),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        taken: AtomicU64::new(0),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        drop: 0,
                        floor: 0,
                        finer_since: AtomicU64::new(u64::MAX),
                        next: Mutex::new(None),
                        ready_since: AtomicU64::new(u64::MAX),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        evicted: AtomicBool::new(false),
                        reset_orphan: AtomicBool::new(false),
                        pool: None,
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 | FINAL => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let len = self.tracked_now(layout);
        let end = self.memory + len;
        let made = crate::watch::track(self.memory, len, true).filter(|t| t.untracked(self.memory, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                self.tracked_len.store(len, Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// The bytes a tracker made now is for ([`tracked_bytes`]).
    fn tracked_now(&self, layout: &victory_formats::texture::Layout) -> usize {
        let mips = self.mips.min(layout.mips.len() as u32);
        tracked_bytes(layout, track_levels(), self.min_viewed_mip.load(Ordering::Acquire), self.drop, mips)
    }

    /// mac (`VICTORY_FINAL_RANGES`): the generation of the final
    /// range that holds all the bytes a tracker of this texture would be
    /// for, if one does (`crate::finals`; the range is kept at the address
    /// the GPU is given, in the pager's window B).
    fn final_cover(&self, layout: &victory_formats::texture::Layout) -> Option<u64> {
        let at = crate::streamed::bound(self.memory);
        crate::finals::covering(at, at + self.tracked_now(layout))
    }

    /// Whether a texture held from a final range ([`FINAL`]) is to be
    /// looked at: its range is another now, or gone.
    fn final_stale(&self) -> bool {
        let Some(layout) = self.layout.as_ref() else { return true };
        // With the check every look counts: its turn comes by the frame.
        crate::finals::check() || self.final_cover(layout) != Some(self.final_gen.load(Ordering::Acquire))
    }

    /// What the final ranges say of this texture at a look in frame
    /// `frame` ([`FinalLook`]). In a final range its tracker goes and its
    /// state is [`FINAL`]; out of one again the state is 0, and the tracker
    /// then made starts with every page changed, so what was written
    /// meanwhile is found by the pages' hashes.
    fn final_look(&self, layout: &victory_formats::texture::Layout, tried: bool, mip_needed: bool, frame: u64) -> FinalLook {
        if !crate::finals::on() {
            return FinalLook::No;
        }
        let state = self.tracked_state.load(Ordering::Acquire);
        let Some(generation) = self.final_cover(layout) else {
            if state == FINAL {
                let _g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                self.tracked_state.store(0, Ordering::Release);
                self.final_gen.store(0, Ordering::Release);
                FINAL_COUNTS[FINAL_LEFT].fetch_add(1, Ordering::Relaxed);
            }
            return FinalLook::No;
        };
        if state != FINAL {
            let old = {
                let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(FINAL, Ordering::Release);
                g.take()
            };
            if old.is_some() {
                TRACKERS_TAKEN.fetch_add(1, Ordering::Release);
                FINAL_COUNTS[FINAL_TRACKERS_GONE].fetch_add(1, Ordering::Relaxed);
            }
            drop(old);
            self.final_gen.store(0, Ordering::Release);
            FINAL_COUNTS[FINAL_ENTERED].fetch_add(1, Ordering::Relaxed);
        }
        let len = self.tracked_now(layout);
        let whole = || vec![(self.memory, self.memory + len)];
        let sum = |on: bool| if on { sampled_sum(self.memory, len) } else { 0 };
        let check = crate::finals::check();
        if !tried || self.final_gen.load(Ordering::Acquire) != generation {
            FINAL_COUNTS[FINAL_TAKEN].fetch_add(1, Ordering::Relaxed);
            return FinalLook::Take(generation, whole(), sum(check));
        }
        if mip_needed {
            FINAL_COUNTS[FINAL_LEVELS].fetch_add(1, Ordering::Relaxed);
            return FinalLook::Take(generation, Vec::new(), sum(check));
        }
        // The check: the title's statement, by a sampled checksum of the
        // bytes every `CHECK_EVERY` frames.
        if check && (frame.wrapping_add(self.memory as u64 >> 12)).is_multiple_of(crate::finals::CHECK_EVERY) {
            let now = sum(true);
            FINAL_COUNTS[FINAL_CHECKED].fetch_add(1, Ordering::Relaxed);
            if now != self.sum.load(Ordering::Relaxed) {
                if FINAL_COUNTS[FINAL_CHANGED].fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        memory = format_args!("{:#x}", self.memory),
                        bytes = len,
                        width = self.width,
                        height = self.height,
                        format = self.console_format,
                        generation,
                        "final ranges (VICTORY_FINAL_RANGES_CHECK): a texture's bytes changed while its streamed chunk was \
                         final; it is uploaded again"
                    );
                }
                return FinalLook::Take(generation, whole(), now);
            }
        }
        FINAL_COUNTS[FINAL_HELD].fetch_add(1, Ordering::Relaxed);
        FinalLook::Held
    }

    /// Drops this texture's write-watch tracker (called outside `VIEWED` / descriptor locks).
    fn detach_tracked(&self) {
        drop(self.take_tracked());
    }

    /// Takes this texture's write-watch tracker off it (outside `VIEWED` and
    /// the descriptor locks), for the caller to drop: several in one hold of
    /// the guard lock (`Tracked::drop_many`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        let taken = g.take();
        if taken.is_some() {
            TRACKERS_TAKEN.fetch_add(1, Ordering::Release);
        }
        taken
    }

    /// `VICTORY_METAL_TEXTURE_AUDIT`: the pages of its memory (as byte runs)
    /// whose bytes now differ from the hashes its uploads recorded, how many
    /// pages were compared and how many bytes were read; `None` while an
    /// upload runs or before any page hash was recorded. Pages with no hash
    /// (shared with a failed or partial upload) and pages known unmapped are
    /// left out.
    fn stale_pages(&self, scratch: &mut Vec<u8>) -> Option<(Vec<(usize, usize)>, usize, usize)> {
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 || self.uploading.load(Ordering::Acquire) {
            return None;
        }
        let (expected, unmapped) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.page_hashes.iter().all(|&h| h == 0) {
                return None;
            }
            (st.page_hashes.clone(), st.unmapped.clone())
        };
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        if scratch.len() < len {
            scratch.resize(len, 0);
        }
        // One kernel read for the whole texture; page by page if a page of
        // it is not readable.
        let whole = crate::host::read_into(memory as *const u8, &mut scratch[..len]);
        let mut stale: Vec<(usize, usize)> = Vec::new();
        let mut compared = 0;
        for (pi, &hash) in expected.iter().enumerate() {
            let p = first_page + pi;
            if hash == 0 || unmapped.contains(&p) {
                continue;
            }
            let (lo, hi) = ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory);
            if lo >= hi || (!whole && !crate::host::read_into((memory + lo) as *const u8, &mut scratch[lo..hi])) {
                continue;
            }
            compared += 1;
            if hash_bytes(&scratch[lo..hi]) != hash {
                match stale.last_mut() {
                    Some((_, end)) if *end == memory + lo => *end = memory + hi,
                    _ => stale.push((memory + lo, memory + hi)),
                }
            }
        }
        Some((stale, compared, len))
    }

    /// A copy wrote subresource (`level`, `slice`) of it on the GPU (`level`
    /// as the Metal texture counts, past any left-out levels). With
    /// `VICTORY_METAL_COPY_SUBS=1` a texture fed from title memory stays fed:
    /// only that subresource becomes the GPU's, and its memory as it is now
    /// counts as uploaded, so the title writing it later is uploaded again
    /// (memory reused for another texture of the same shape) and every other
    /// subresource keeps following title memory (finer levels streamed in
    /// after the coarser ones were copied). Otherwise, and for textures
    /// that are not fed, as [`MetalTexture::gpu_wrote`].
    pub(crate) fn gpu_wrote_sub(&self, level: u32, slice: u32) {
        if !copy_subs() || self.target || self.gpu_written.load(Ordering::Relaxed) {
            return self.gpu_wrote();
        }
        let Some(layout) = self.layout.as_ref() else {
            return self.gpu_wrote();
        };
        let three_d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
        let slices = if three_d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let (level, slice) = (level + self.drop, if three_d { 0 } else { slice });
        if level >= mips || slice >= slices {
            return self.gpu_wrote();
        }
        let sub = (slice * mips + level) as usize;
        // Hashed on the recording thread at each copy: subresources past
        // 4 MiB (a 5808x5808 BC1 map is 16.8 MB) are left to the GPU whole.
        let Some(&(a, b)) = self.spans.get(sub).filter(|&&(a, b)| b.saturating_sub(a) <= COPY_SUB_BYTES) else {
            return self.gpu_wrote();
        };
        let memory = self.memory;
        // Its memory now: what the title has to change to take it back.
        let mut bytes = vec![0u8; b.saturating_sub(a)];
        let hash = if bytes.is_empty() || !crate::host::read_into((memory + a) as *const u8, &mut bytes) {
            1
        } else {
            hash_bytes(&bytes)
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let count = (slices * mips) as usize;
            if st.hashes.len() != count {
                st.hashes.resize(count, 0);
            }
            st.hashes[sub] = hash;
            st.gpu_subs.insert(sub);
            // Pages intersecting it: wholly contained pages hash straight from
            // `bytes`; shared/sub-page pages hash once every active intersecting
            // subresource has a recorded hash (overlaying `bytes` over `[a, b)`).
            let page = crate::watch::PAGE;
            let len = layout.size as usize;
            let first_page = memory / page;
            if hash != 1 && !st.page_hashes.is_empty() {
                let p0 = (memory + a) / page;
                let p1 = (memory + b).div_ceil(page);
                let mut page_buf = Vec::new();
                for p in p0..p1 {
                    let Some(pi) = p.checked_sub(first_page).filter(|&pi| pi < st.page_hashes.len()) else {
                        continue;
                    };
                    let (olo, ohi) = ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory);
                    if olo >= a && ohi <= b {
                        st.page_hashes[pi] = hash_bytes(&bytes[olo - a..ohi - a]);
                    } else if !st.unmapped.contains(&p)
                        && page_ready_for_hash(olo, ohi, count, mips, self.drop, &st.hashes, &[], |s| {
                            self.spans.get(s).copied().unwrap_or((0, len))
                        })
                    {
                        page_buf.resize(ohi - olo, 0);
                        if crate::host::read_into((memory + olo) as *const u8, &mut page_buf) {
                            let ov_lo = a.max(olo);
                            let ov_hi = b.min(ohi);
                            if ov_lo < ov_hi {
                                page_buf[ov_lo - olo..ov_hi - olo].copy_from_slice(&bytes[ov_lo - a..ov_hi - a]);
                            }
                            st.page_hashes[pi] = hash_bytes(&page_buf);
                        }
                    }
                }
            }
        }
        if texture_audit().is_some() {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            if n < 100 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    memory = format_args!("{memory:#x}"),
                    format = self.format,
                    width = self.width,
                    height = self.height,
                    level,
                    slice,
                    tried = self.tried.load(Ordering::Relaxed),
                    "metal: a copy wrote one subresource of a fed texture (VICTORY_METAL_COPY_SUBS)"
                );
            }
        }
        self.written.store(crate::frame::current(), Ordering::Relaxed);
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        note_taken_over(self, "copy into it");
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_requested(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        if self.tried.load(Ordering::Acquire) && !self.needs_mip_upload.load(Ordering::Acquire) {
            return None;
        }
        let work = self.take_dirty(frame);
        if work.is_none() && self.needs_mip_upload.load(Ordering::Acquire) {
            queue_upload(self);
        }
        work
    }

    fn should_check(&self, frame: u64, force: bool) -> bool {
        if self.checked.swap(frame, Ordering::Relaxed) != frame || force {
            return true;
        }
        let pending = self.needs_mip_upload.load(Ordering::Acquire);
        if pending && crate::stream_times::on() {
            crate::stream_times::mip_followup();
        }
        pending
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        if !self.should_check(frame, force_check) {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        // Marked before `needs_mip_upload` is cleared, so there is no moment at which it reads as done ([`upload_unqueued`]).
        if !tried || self.needs_mip_upload.load(Ordering::Acquire) {
            self.taken.store(UPLOAD_EPOCH.load(Ordering::Acquire), Ordering::Release);
        }
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        // mac (`VICTORY_FINAL_RANGES`): in a final range it has
        // no tracker and is taken once per generation.
        match self.final_look(layout, tried, mip_needed, frame) {
            FinalLook::No => {}
            FinalLook::Held => return None,
            FinalLook::Take(generation, copy, sum) => {
                if self.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        self.needs_mip_upload.store(true, Ordering::Release);
                    }
                    return None;
                }
                self.final_gen.store(generation, Ordering::Release);
                return Some((true, tried, copy, Vec::new(), sum));
            }
        }
        // mac: a view names a finer level than the tracker covers: it is
        // made again, wider (`VICTORY_METAL_TRACK_LEVELS`).
        if track_levels()
            && self.tracked_state.load(Ordering::Acquire) == 1
            && self.tracked_now(layout) > self.tracked_len.load(Ordering::Relaxed)
        {
            self.detach_tracked();
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_ref() else {
                if mip_needed {
                    self.needs_mip_upload.store(true, Ordering::Release);
                }
                return None;
            };
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(memory, memory + len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else if full_texture_check() {
            // Let the detiler hash the same bytes it converts and uploads.
            // Its per-subresource comparison covers every byte in the span.
            (Vec::new(), Vec::new(), 0)
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if !self.claim_upload(mip_needed, || {
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
        }) {
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    /// A concurrent upload owns the image. Return this take to its tracker
    /// and keep any newly exposed mips pending for the next refresh.
    fn claim_upload(&self, mip_needed: bool, retry: impl FnOnce()) -> bool {
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            retry();
            return false;
        }
        self.taken.store(UPLOAD_EPOCH.load(Ordering::Acquire), Ordering::Release);
        true
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch);
    }

    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        let mut unmapped_first_subs: Vec<usize> = Vec::new();
        let initialize_zeros = zero_unmapped();
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !initialize_zeros && !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let min_mip = {
                let v = self.min_viewed_mip.load(Ordering::Acquire);
                if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
            };
            // On re-uploads, hash each touched 64 KiB page slice belonging to this
            // texture first so false-dirty, shared-page and unchanged re-faults
            // skip detiling and GPU blits altogether.
            let real_changed: Vec<(usize, usize)> = if tried {
                let mut dirty_pis: Vec<usize> = Vec::new();
                for &(f, e) in copy.iter().chain(zero) {
                    let lo = f.max(memory) / page;
                    let hi = e.min(memory + len).div_ceil(page);
                    for p in lo..hi {
                        if p >= first_page && p - first_page < num_pages {
                            dirty_pis.push(p - first_page);
                        }
                    }
                }
                dirty_pis.sort_unstable();
                dirty_pis.dedup();
                let n_dirty = dirty_pis.len() as u64;
                let keep_mode = keep_unmapped_mode();
                let mut met_unmapped = 0u32;
                if !dirty_pis.is_empty() {
                    ensure_tiled(&mut tiled_vec);
                    let tiled = &mut tiled_vec[..len];
                    let fast = VERIFY_FAST.load(Ordering::Relaxed);
                    let mut zero_hits = 0u64;
                    for pi in dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) {
                            // VICTORY_METAL_KEEP_UNMAPPED: a page that held uploaded bytes keeps them.
                            if keep_mode != 0 && st.page_hashes[pi] > 1 {
                                met_unmapped += 1;
                                if keep_mode == 1 {
                                    continue;
                                }
                            }
                            1
                        } else {
                            crate::host::copy_mapped(
                                tiled[off_lo..off_hi].as_mut_ptr(),
                                (memory + off_lo) as *const u8,
                                off_hi - off_lo,
                                false,
                            );
                            verify_page_hash(&tiled[off_lo..off_hi], st.page_hashes[pi], fast, &mut zero_hits)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                    if zero_hits > 0 {
                        ZERO_PAGE_HITS.fetch_add(zero_hits, Ordering::Relaxed);
                    }
                }
                if met_unmapped > 0 {
                    note_unmapped(met_unmapped);
                }
                if crate::stream_times::on() {
                    crate::stream_times::pages(n_dirty, changed_pages.len() as u64);
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            // Nothing changed and every viewed subresource has its first
            // upload's hash: the plan below would come out empty.
            if tried
                && real_changed.is_empty()
                && VERIFY_FAST.load(Ordering::Relaxed)
                && (0..sub_count).all(|sub| sub as u32 % mips < min_mip || st.hashes[sub] != 0)
            {
                CLEAN_PLAN_SKIPS.fetch_add(1, Ordering::Relaxed);
                self.sum.store(sum, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            let eager = eager_mips_mode();
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let (a, b) = span(sub);
                // `VICTORY_METAL_EAGER_MIPS`: a level finer than the views ask
                // for goes too when some of it is mapped and the title wrote
                // it since the last take (`1`, `all`) or this is the
                // texture's first upload (`all`).
                let early = mip < min_mip
                    && match eager {
                        1 => tried && overlaps(&real_changed, a, b),
                        3 => !tried || overlaps(&real_changed, a, b),
                        _ => false,
                    }
                    && !all_pages_unmapped(&st.unmapped, memory + a, memory + b);
                if mip < min_mip && !early {
                    continue;
                }
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b);
                let gpu_sub = st.gpu_subs.contains(&sub);
                if gpu_sub && (!tried || st.hashes[sub] == 0) {
                    // Whole, before the texture's first upload too: the hash
                    // below says whether the title wrote it since the copy.
                    if !tried {
                        first_upload_subs.push(sub);
                    }
                    plan.push((sub, None));
                    continue;
                }
                if !tried || st.hashes[sub] == 0 {
                    if !initialize_zeros && unmapped_all {
                        st.hashes[sub] = 1;
                        unmapped_first_subs.push(sub);
                        continue;
                    }
                    if early {
                        EAGER_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                        EAGER_COUNTS[3].fetch_add(((b - a) / 1024) as u64, Ordering::Relaxed);
                    } else if eager != 0 && tried && !unmapped_all {
                        // A level views already ask for, never uploaded:
                        // the draws since its view sampled what it held.
                        EAGER_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                        EAGER_COUNTS[4].fetch_add(((b - a) / 1024) as u64, Ordering::Relaxed);
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                if gpu_sub {
                    // Whole: the hash below says whether the title wrote it.
                    plan.push((sub, None));
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            // A streamed allocation can hold only the currently viewed
            // coarser mips. Full checking probes each planned span below.
            if !full_texture_check() && sum == 1 && !crate::texture::committed(memory as *const u8, len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let level = u32::from(self.min_viewed_mip.load(Ordering::Acquire));
            let first = if full_texture_check() && level < mips { level } else { 0 };
            for sub in 0..sub_count {
                if sub as u32 % mips >= first {
                    plan.push((sub, None));
                }
            }
        }
        if self.drop > 0 {
            plan.retain(|&(sub, _)| sub as u32 % mips >= self.drop);
            first_upload_subs.retain(|&sub| sub as u32 % mips >= self.drop);
            unmapped_first_subs.retain(|&sub| sub as u32 % mips >= self.drop);
        }
        if plan.is_empty() {
            if is_tracked {
                if !unmapped_first_subs.is_empty() {
                    let mut candidate_pages: Vec<usize> = Vec::new();
                    for sub in unmapped_first_subs {
                        let (a, b) = span(sub);
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                candidate_pages.push(p - first_page);
                            }
                        }
                    }
                    candidate_pages.sort_unstable();
                    candidate_pages.dedup();
                    for pi in candidate_pages {
                        let p = first_page + pi;
                        let (olo, ohi) = page_range(pi);
                        if st.unmapped.contains(&p)
                            && page_ready_for_hash(olo, ohi, sub_count, mips, self.drop, &st.hashes, &[], span)
                        {
                            st.page_hashes[pi] = 1;
                        }
                    }
                }
                if tried {
                    for &(pi, _, _, h) in &changed_pages {
                        st.page_hashes[pi] = h;
                    }
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            TILED.with(|buf| {
                let mut slot = buf.borrow_mut();
                if tiled_vec.capacity() > slot.capacity() {
                    *slot = tiled_vec;
                }
            });
            return;
        }
        ensure_tiled(&mut tiled_vec);
        let mut retry_ranges = Vec::new();
        {
            let tiled = &mut tiled_vec[..len];
            // Read only the tiled bytes actually needed by the plan.
            let mut read_spans: Vec<(usize, usize)> = Vec::new();
            let mut unavailable = Vec::new();
            let check_span = !is_tracked && full_texture_check();
            for &(sub, ref band) in &plan {
                let (a, b) = match band {
                    Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                    None => span(sub),
                };
                if a < b && !read_spans.contains(&(a, b)) {
                    if check_span {
                        // The kernel may copy a prefix before reporting an
                        // unmapped page. Consume a span only on success.
                        if !crate::host::read_into((memory + a) as *const u8, &mut tiled[a..b]) {
                            unavailable.push((a, b));
                        }
                    } else {
                        read_span(tiled, memory, a, b, &st.unmapped);
                    }
                    read_spans.push((a, b));
                }
            }
            if !unavailable.is_empty() {
                plan.retain(|&(sub, _)| (initialize_zeros && st.hashes[sub] == 0) || !unavailable.contains(&span(sub)));
            }
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            let mut unstaged = Vec::new();
            let mut pending = plan.into_iter();
            while let Some((sub, band)) = pending.next() {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.set(TEST_DETILE_FAILS.get() + 1);
                            failed_subs.push(sub);
                            if retry_texture_staging() {
                                unstaged.push(sub);
                            }
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.set(TEST_DETILE_FAILS.get() + 1);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip: mip - self.drop,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                let hash = if unavailable.contains(&(a, b)) {
                    // Only first uploads can reach this path for unavailable spans.
                    // Leave overlapping, readable spans intact in the tiled buffer.
                    1
                } else {
                    hash_bytes(&tiled[a..b])
                };
                let gpu_sub = st.gpu_subs.contains(&sub);
                if (tried || gpu_sub) && st.hashes[sub] != 2 && st.hashes[sub] == hash {
                    continue;
                }
                if gpu_sub {
                    st.gpu_subs.remove(&sub);
                }
                if !initialize_zeros && !tried && hash == 1 {
                    // The legacy path assumes fresh textures contain zeros.
                    st.hashes[sub] = 1;
                    continue;
                }
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.set(TEST_DETILE_FAILS.get() + 1);
                    failed_subs.push(sub);
                    if retry_texture_staging() {
                        unstaged.push(sub);
                        for (rest, _) in pending {
                            failed_subs.push(rest);
                            unstaged.push(rest);
                        }
                    }
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if initialize_zeros && hash == 1 {
                    // A heap allocation can retain the previous texture's
                    // bytes. Write the zero-filled source explicitly.
                    linear.fill(0);
                    Ok(())
                } else if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Split large 2D frames (e.g. 1920x1088 video textures) across rayon workers.
                    let band_rows = (info.height.div_ceil(4) + 1) & !1;
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.set(TEST_DETILE_FAILS.get() + 1);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip: mip - self.drop,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            // A full allocation can stop the plan after earlier uploads were
            // recorded. A failed row allocation can coexist with successful
            // bands of the same subresource. Keep those commands and hashes.
            if !unstaged.is_empty() {
                unstaged.sort_unstable();
                unstaged.dedup();
                for &sub in &unstaged {
                    let (a, b) = span(sub);
                    retry_ranges.push((memory + a, memory + b));
                }
            }
            if is_tracked {
                // Record page hashes for every page intersecting newly uploaded
                // (or newly marked-unmapped) subresources once all active
                // subresources on that page have been uploaded without error,
                // including sub-page coarse mips and mip tails.
                let mut candidate_pages: Vec<usize> = Vec::new();
                for sub in first_upload_subs.into_iter().chain(unmapped_first_subs) {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            candidate_pages.push(p - first_page);
                        }
                    }
                }
                candidate_pages.sort_unstable();
                candidate_pages.dedup();
                for pi in candidate_pages {
                    let p = first_page + pi;
                    let (olo, ohi) = page_range(pi);
                    if !page_ready_for_hash(olo, ohi, sub_count, mips, self.drop, &st.hashes, &failed_subs, span) {
                        continue;
                    }
                    st.page_hashes[pi] = if st.unmapped.contains(&p) {
                        1
                    } else {
                        fill_uncovered_page_bytes(tiled, memory, olo, ohi, &read_spans);
                        hash_bytes(&tiled[olo..ohi])
                    };
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
                // A failed range can share a page with a successfully staged
                // mip (including on the initial upload). Force a fresh hash
                // for every intersecting page when the tracker returns it.
                for &(from, to) in &retry_ranges {
                    if from < to {
                        st.page_hashes[from / page - first_page..to.div_ceil(page) - first_page].fill(0);
                    }
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
        self.tried.store(true, Ordering::Relaxed);
        if retry_ranges.is_empty() {
            self.sum.store(sum, Ordering::Relaxed);
        } else {
            drop(st);
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    // Union with writes since the take, preserving map/unmap
                    // classification for the next take under the watch lock.
                    t.retry(&retry_ranges);
                }
            }
            // Zero is outside sampled_sum's range. Untracked textures must
            // retry even if the title leaves its memory unchanged.
            self.sum.store(0, Ordering::Relaxed);
            self.needs_mip_upload.store(true, Ordering::Release);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 5 {
                tracing::warn!(format = self.format, width = self.width, height = self.height,
                    unstaged_subresources = retry_ranges.len(), "metal: retrying unstaged texture subresources");
            }
        }
        self.uploading.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The zero-page comparison gives what the full
    /// hash gives, for zero and changed pages of every length up to a page.
    #[test]
    fn clean_page_verification_keeps_the_full_hash() {
        let page = crate::watch::PAGE;
        for n in (0..=96).chain([4095, 4096, 4097, page - 1, page, page + 1]) {
            let mut data = vec![0u8; n];
            let mut hits = 0;
            assert_eq!(verify_page_hash(&data, 1, true, &mut hits), hash_bytes(&data));
            assert_eq!(hits, u64::from(n <= page));
            assert_eq!(verify_page_hash(&data, 1, false, &mut hits), hash_bytes(&data));
            assert_eq!(hits, u64::from(n <= page));
            for i in [0, n / 2, n.saturating_sub(1)] {
                if i < n {
                    data[i] = 128;
                    let expected = hash_bytes(&data);
                    assert_ne!(expected, 1);
                    assert_eq!(verify_page_hash(&data, 1, true, &mut hits), expected);
                    assert_eq!(verify_page_hash(&data, expected, true, &mut hits), expected);
                    data[i] = 0;
                }
            }
            assert_eq!(hits, u64::from(n <= page));
        }
    }

    /// `VICTORY_METAL_TRACK_LEVELS`: a tracker is for the levels that are
    /// uploaded: from the finer of the first level a view names and the
    /// first the texture has; all of the texture without the switch, with
    /// no view yet and nothing dropped, and for a view of level 0.
    #[test]
    fn a_tracker_covers_the_levels_that_are_uploaded() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth: 1,
            mips: 9,
            element_bytes: 8,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let l = Layout::new(&desc).expect("a layout");
        let whole = l.size as usize;
        assert_eq!(tracked_bytes(&l, false, 3, 2, 9), whole, "off: the whole chain");
        assert_eq!(tracked_bytes(&l, true, u8::MAX, 0, 9), whole, "no view yet, nothing dropped");
        assert_eq!(tracked_bytes(&l, true, 0, 0, 9), whole, "a view of level 0");
        assert_eq!(tracked_bytes(&l, true, 200, 0, 9), whole, "a level it does not have counts as none");
        let from = |level: u32| l.bytes_from(level) as usize;
        assert_eq!(tracked_bytes(&l, true, 3, 0, 9), from(3), "from the view's first level");
        assert_eq!(tracked_bytes(&l, true, u8::MAX, 2, 9), from(2), "no view yet: from the first level it has");
        assert_eq!(tracked_bytes(&l, true, 1, 2, 9), from(2), "a view finer than it has: what it has");
        assert_eq!(tracked_bytes(&l, true, 4, 2, 9), from(4));
        assert!(from(3) * 8 < whole, "three levels less is far less memory: {} of {whole}", from(3));
        // More than one slice: each holds its whole chain, so all of it.
        let array = Layout::new(&Desc { depth: 2, ..desc }).expect("a layout");
        assert_eq!(tracked_bytes(&array, true, 3, 0, 9), array.size as usize);
    }

    /// A texture leaves out the levels before its view's first, at most three,
    /// and only a plain sampled 2D one of one slice.
    #[test]
    fn a_view_from_a_coarse_level_leaves_the_finer_ones_out() {
        // Shader read and pixel-format views: what a sampled texture is made with.
        const SAMPLED: u64 = 1 | 0x10;
        let drop = |want| view_drop_rule(kind::TWO, 1, SAMPLED, false, true, 9, want);
        assert_eq!(drop(None), 0, "a lookup for no view");
        assert_eq!(drop(Some(0)), 0);
        assert_eq!((drop(Some(1)), drop(Some(2)), drop(Some(3))), (1, 2, 3));
        assert_eq!(drop(Some(8)), 3, "levels 3 and coarser count as one");
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED, false, true, 3, Some(3)), 2, "one level is left");
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED, false, true, 1, Some(3)), 0);
        // Not for a texture shaders write or passes render into, nor a target,
        // an array, a multisampled one, or one too small or without a layout.
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED | 2, false, true, 9, Some(3)), 0);
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED | 4, false, true, 9, Some(3)), 0);
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED, true, true, 9, Some(3)), 0);
        assert_eq!(view_drop_rule(kind::TWO_ARRAY, 1, SAMPLED, false, true, 9, Some(3)), 0);
        assert_eq!(view_drop_rule(kind::TWO, 4, SAMPLED, false, true, 9, Some(3)), 0);
        assert_eq!(view_drop_rule(kind::TWO, 1, SAMPLED, false, false, 9, Some(3)), 0);
    }

    #[test]
    fn noticed_ranges_merge_in_order_and_keep_their_remaps() {
        let mut v = vec![(30, 40, false), (0, 10, false), (10, 20, true), (35, 50, false), (60, 70, false)];
        merge_noticed(&mut v);
        assert_eq!(v, vec![(0, 20, true), (30, 50, false), (60, 70, false)]);
        let mut none: Vec<(usize, usize, bool)> = Vec::new();
        merge_noticed(&mut none);
        assert!(none.is_empty());
    }

    #[test]
    fn eager_mips_uploads_a_finer_level_the_title_writes_before_a_view_asks() {
        if super::super::metal().is_none() {
            println!("SKIPPED eager mips: no Metal bridge");
            return;
        }
        let page = crate::watch::PAGE;
        // Off counts only and leaves level 0 for its view; `1` uploads it at
        // the write, `all` with the rest at the first upload.
        for (mode, first, uploaded) in [(2u8, false, false), (1, false, true), (3, true, true)] {
            EAGER_TEST.with(|m| m.set(Some(mode)));
            let res = crate::resource::test_texture(64, 64, 28, 1);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("RGBA8 desc");
            desc.mip_levels = 2;
            let layout = crate::resource::texture_layout(&desc).expect("RGBA8 layout").planes[0].layout.clone();
            let mem = crate::watch::tests::pool((layout.size as usize).div_ceil(page));
            // SAFETY: own write-watched pool covering the layout.
            unsafe { std::ptr::write_bytes(mem as *mut u8, 0x3c, layout.size as usize) };
            let tex = make(mem, &desc, 0, None).expect("Metal 2-mip RGBA8 texture");
            assert!(tex.ensure_tracked());
            tex.min_viewed_mip.store(1, Ordering::Release);
            let mut stream = Stream::default();
            drop(tex.refresh(300, &mut stream).expect("first upload"));
            assert_eq!(tex.state.lock().unwrap().hashes[0] != 0, first, "mode {mode}: level 0 at the first upload");
            // The title streams level 0 in before any view asks for it.
            let (a, b) = tex.spans[0];
            // SAFETY: inside the write-watched pool.
            unsafe { std::ptr::write_bytes((mem + a) as *mut u8, 0x5a, b - a) };
            drop(tex.refresh(301, &mut stream));
            let st = tex.state.lock().unwrap();
            assert_eq!(st.hashes[0] != 0, uploaded, "mode {mode}: level 0 uploaded at the write");
            assert_ne!(st.hashes[1], 0);
            drop(st);
            drop(tex);
            crate::object::release_ref(res);
            crate::watch::tests::free(mem);
        }
        EAGER_TEST.with(|m| m.set(None));
    }

    #[test]
    fn a_finer_texture_view_uploads_before_the_next_submission_in_the_same_frame() {
        if super::super::metal().is_none() {
            println!("SKIPPED finer texture view: no Metal bridge");
            return;
        }
        let resource = crate::resource::test_texture(64, 64, 28, 1);
        let (_, mut desc) = crate::resource::texture_memory(resource).expect("test texture");
        desc.mip_levels = 2;
        let len = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.size as usize;
        for during_first_upload in [true, false] {
            let memory = crate::watch::tests::pool(len.div_ceil(crate::watch::PAGE));
            // SAFETY: this texture owns the memory reserved for the test.
            unsafe { std::ptr::write_bytes(memory as *mut u8, 0x65, len) };
            let tex = Arc::new(make(memory, &desc, 0, None).expect("Metal texture"));
            note_viewed_mip(&tex, 1);
            let first = tex.take_dirty(42).expect("first texture upload");
            let mut cmds = Vec::new();
            let mut staging = StagingBatch::default();
            if during_first_upload {
                note_viewed_mip(&tex, 0);
                assert!(tex.upload_queued.load(Ordering::Relaxed));
                assert!(tex.take_requested(42).is_none(), "the first upload owns the texture");
                assert!(tex.needs_mip_upload.load(Ordering::Acquire), "the request stays pending");
            }
            tex.detile_dirty(&first, &mut cmds, &mut staging);
            if !during_first_upload {
                assert_eq!(cmds.iter().map(|c| c.mip).collect::<Vec<_>>(), [1]);
                note_viewed_mip(&tex, 0);
            }
            let followup = tex.take_requested(42).expect("finer mip in the same frame");
            tex.detile_dirty(&followup, &mut cmds, &mut staging);
            let mut uploaded: Vec<_> = cmds.iter().map(|c| c.mip).collect();
            uploaded.sort_unstable();
            assert_eq!(uploaded, [0, 1]);
            {
                let mut pending = UNTRIED.lock().unwrap();
                pending.retain(|t| !Arc::ptr_eq(t, &tex));
                tex.upload_queued.store(false, Ordering::Relaxed);
                HAS_UNTRIED.store(!pending.is_empty(), Ordering::Release);
            }
            drop((first, followup, staging, tex));
            crate::watch::tests::free(memory);
        }
        crate::object::release_ref(resource);
    }

    #[test]
    fn missing_texture_data_replaces_old_gpu_bytes_and_refreshes_when_mapped() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let Some(m) = super::super::metal() else {
            println!("SKIPPED missing texture data: no Metal bridge");
            return;
        };
        const ROW: u64 = 256;
        const BYTES: usize = ROW as usize * 64;
        let res = crate::resource::test_texture(64, 64, 28, 0);
        let (_, desc) = crate::resource::texture_memory(res).unwrap();
        let size = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.size as usize;
        let poison = m.new_buffer(BYTES).unwrap();
        // SAFETY: this shared buffer has BYTES bytes.
        unsafe { std::ptr::write_bytes(poison.cpu as *mut u8, 0x5b, BYTES) };
        let result = m.new_buffer(2 * BYTES).unwrap();
        for tracked in [false, true] {
            // SAFETY: fresh process-local reservation, committed later in the test.
            let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) };
            assert!(!at.is_null());
            let memory = at as usize;
            let tex = make(memory, &desc, 0, None).unwrap();
            let mut stream = Stream::default();
            stream.upload(poison.handle, 0, ROW, BYTES as u64, tex.handle, 0, 0, [0; 3], [64, 64, 1]);
            let missing = [(memory, memory + size)];
            let upload = |stream: &mut Stream, tried, copy: &[(usize, usize)], zero: &[(usize, usize)], offset| {
                let mut cmds = Vec::new();
                let mut staging = StagingBatch::default();
                tex.detile_dirty_inner(tracked, tried, copy, zero, 1, &mut cmds, &mut staging);
                for c in cmds {
                    stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                }
                stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], result.handle, offset, ROW, BYTES as u64);
                staging.finish()
            };
            let first = upload(&mut stream, false, &[], if tracked { &missing } else { &[] }, 0);
            // SAFETY: commit and fill the same reservation with valid texture bytes.
            unsafe {
                assert_eq!(VirtualAlloc(at, size, MEM_COMMIT, PAGE_READWRITE), at);
                std::ptr::write_bytes(at.cast::<u8>(), 0x6d, size);
            }
            let mapped = upload(&mut stream, true, &missing, &[], BYTES as u64);
            let errors = m.errors();
            let serial = m.submit(&mut stream).unwrap();
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), errors);
            // SAFETY: the completed blits wrote two BYTES-sized slices.
            let read = unsafe { std::slice::from_raw_parts(result.cpu as *const u8, 2 * BYTES) };
            let initial = if zero_unmapped() { 0 } else { 0x5b };
            assert!(read[..BYTES].iter().all(|&b| b == initial), "first upload, tracked={tracked}");
            assert!(read[BYTES..].iter().all(|&b| b == 0x6d), "later upload, tracked={tracked}");
            drop((first, mapped, tex));
            // SAFETY: release this test's private reservation after the GPU work.
            assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        }
        m.release(poison.handle);
        m.release(result.handle);
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    /// Staging fails after one of three slices, while the guest writes a page
    /// that the frame's watch take already consumed. Check actual blit bytes.
    fn partial_staging_retry(tracked: bool, side: usize) {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED staging retry: no Metal bridge");
            return;
        };
        let bytes = side * side * 4;
        let res = crate::resource::test_texture(side as u64, side as u32, 28, 1);
        let (_, mut desc) = crate::resource::texture_memory(res).unwrap();
        desc.depth_or_array_size = 3;
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let page = crate::watch::PAGE;
        let memory = crate::watch::tests::pool((layout.size as usize).div_ceil(page));
        let t = make(memory, &desc, 0, None).unwrap();
        let mut expected = Vec::with_capacity(3 * bytes);
        for slice in 0..3 {
            let start = layout.offset(0, 0, 0, slice).unwrap() as usize;
            let value = 55 + slice as u8;
            assert!(start + bytes <= layout.size as usize);
            // SAFETY: own, disjoint linear array slices.
            unsafe { std::ptr::write_bytes((memory + start) as *mut u8, value, bytes) };
            expected.resize(expected.len() + bytes, value);
        }
        if !tracked {
            // Exercise the real untracked checksum/refresh branches using
            // memory whose contents the test controls.
            t.tracked_state.store(2, Ordering::Release);
        }
        let (is_tracked, tried, copy, zero, sum) = t.take_dirty_inner(10, false).unwrap();
        assert_eq!(is_tracked, tracked);
        assert!(!tried);
        if tracked {
            // An unrelated write between take and rearm must survive the rearm.
            // SAFETY: the first byte of our allocation.
            unsafe { (memory as *mut u8).write_volatile(99) };
            expected[0] = 99;
        }
        let mut first = StagingBatch { fail_after: Some(1), ..Default::default() };
        let mut commands = Vec::new();
        t.detile_dirty_inner(is_tracked, tried, &copy, &zero, sum, &mut commands, &mut first);
        assert_eq!(commands.iter().map(|c| c.slice).collect::<Vec<_>>(), [0]);
        if !retry_texture_staging() {
            assert!(!t.needs_mip_upload.load(Ordering::Acquire));
            assert_eq!(t.sum.load(Ordering::Relaxed), sum);
            drop((first, t));
            crate::watch::tests::free(memory);
            return;
        }
        assert_eq!(t.sum.load(Ordering::Relaxed), 0, "partial refresh cannot certify the entire texture");
        if tracked {
            let g = t.tracked.lock().unwrap();
            assert!(!g.as_ref().unwrap().clean(), "retry rearmed the tracker");
            let st = t.state.lock().unwrap();
            let failed_start = t.spans[1].0 / page;
            assert!(st.page_hashes[failed_start..].iter().all(|&hash| hash == 0));
        }
        let mut stream = Stream::default();
        for c in commands {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        let first_staging = first.finish().unwrap();
        // No guest write occurs after the failed request. In particular the
        // untracked sampled checksum of the next pass equals the first one.
        let (tracked_again, tried, copy, zero, next_sum) = t.take_dirty_inner(11, false).expect("retry without another write");
        assert_eq!(tracked_again, tracked);
        assert!(tried);
        if tracked {
            assert!(copy.iter().any(|&(from, to)| from <= memory && memory < to), "write since the take");
            for &(from, to) in &t.spans[1..] {
                assert!(copy.iter().any(|&(a, b)| a <= memory + from && memory + to <= b), "failed or unvisited slice");
            }
        } else {
            assert_eq!(sum, next_sum);
        }
        let mut second = StagingBatch::default();
        let mut commands = Vec::new();
        t.detile_dirty_inner(tracked_again, tried, &copy, &zero, next_sum, &mut commands, &mut second);
        assert_eq!(commands.iter().map(|c| c.slice).collect::<Vec<_>>(), [1, 2], "first recorded slice stays valid");
        for c in commands {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        let second_staging = second.finish().unwrap();
        let output = m.new_buffer(3 * bytes).unwrap();
        for slice in 0..3 {
            stream.download(t.handle, 0, slice, [0; 3], [side as u32, side as u32, 1],
                output.handle, slice as u64 * bytes as u64, (4 * side) as u64, bytes as u64);
        }
        let errors = m.errors();
        let serial = m.submit(&mut stream).unwrap();
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        // SAFETY: the downloads completed and the shared buffer is still held.
        let actual = unsafe { std::slice::from_raw_parts(output.cpu as *const u8, 3 * bytes) };
        assert!(actual == expected.as_slice(), "all three Metal slices must match source bytes");
        let mut clean = Stream::default();
        assert!(t.refresh(12, &mut clean).is_none(), "clean after completed retry");
        assert!(clean.is_empty());
        m.release(output.handle);
        drop((first_staging, second_staging, t));
        crate::watch::tests::free(memory);
    }

    #[test]
    fn tracked_full_staging_failure_preserves_new_writes_and_unvisited_slices() {
        partial_staging_retry(true, 128);
        // All three 64x64 RGBA8 slices share one tracked 64 KiB page.
        partial_staging_retry(true, 64);
    }

    #[test]
    fn untracked_full_staging_failure_retries_an_unchanged_checksum() {
        partial_staging_retry(false, 128);
    }

    #[test]
    fn failed_partial_row_staging_retries_unchanged_source_bytes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED row staging retry: no Metal bridge");
            return;
        };
        const ROW: usize = 1024;
        const BYTES: usize = ROW * 256;
        let res = crate::resource::test_texture(256, 256, 28, 1);
        let (_, desc) = crate::resource::texture_memory(res).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let page = crate::watch::PAGE;
        let memory = crate::watch::tests::pool((layout.size as usize).div_ceil(page));
        assert!(layout.size as usize >= BYTES);
        // SAFETY: our allocation is at least BYTES long.
        unsafe { std::ptr::write_bytes(memory as *mut u8, 41, BYTES) };
        let t = make(memory, &desc, 0, None).unwrap();
        assert!(t.ensure_tracked());
        let mut stream = Stream::default();
        let initial = t.refresh(20, &mut stream).unwrap();
        // The first and last pages form two separate dirty row bands.
        for (offset, byte) in [(0, 53), (BYTES - 1, 97)] {
            // SAFETY: one byte inside the write-watched allocation.
            unsafe { ((memory + offset) as *mut u8).write_volatile(byte) };
        }
        let (tracked, tried, copy, zero, sum) = t.take_dirty_inner(21, false).unwrap();
        let mut partial = StagingBatch { fail_after: Some(1), ..Default::default() };
        let mut commands = Vec::new();
        let fails = TEST_DETILE_FAILS.get();
        t.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut commands, &mut partial);
        assert_eq!(TEST_DETILE_FAILS.get(), fails + 1);
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].origin[1], 0);
        if !retry_texture_staging() {
            assert!(!t.needs_mip_upload.load(Ordering::Acquire));
            assert!(t.take_dirty_inner(22, false).is_none());
            drop((initial, partial, t));
            crate::watch::tests::free(memory);
            return;
        }
        assert!(commands[0].size[1] < 256, "the first band was recorded, the next allocation failed");
        for c in commands {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        let partial_staging = partial.finish().unwrap();
        let retried = t.refresh_now(21, &mut stream).expect("copy source retries in the same frame");
        let result = m.new_buffer(BYTES).unwrap();
        stream.download(t.handle, 0, 0, [0; 3], [256, 256, 1], result.handle, 0, ROW as u64, BYTES as u64);
        let errors = m.errors();
        let serial = m.submit(&mut stream).unwrap();
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        // SAFETY: the shared readback holds BYTES and the GPU finished.
        let data = unsafe { std::slice::from_raw_parts(result.cpu as *const u8, BYTES) };
        assert_eq!((data[0], data[BYTES-1]), (53,97));
        assert!(data[1..BYTES-1].iter().all(|&v| v == 41));
        assert!(t.take_dirty_inner(22, false).is_none());
        m.release(result.handle);
        drop((initial, partial_staging, retried, t));
        crate::watch::tests::free(memory);
    }

    #[test]
    fn untracked_streamed_mips_refresh_while_finer_pages_are_unavailable() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(m) = super::super::metal() else {
            println!("SKIPPED streamed mip readback: no Metal bridge");
            return;
        };
        const COARSE: usize = 128 * 128 * 4;
        const FINE: usize = 256 * 256 * 4;
        let resource = crate::resource::test_texture(256, 256, 28, 1);
        let (_, mut desc) = crate::resource::texture_memory(resource).unwrap();
        desc.mip_levels = 2;
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        assert_eq!(layout.size as usize, COARSE + FINE);
        assert_eq!(layout.offset(1, 0, 0, 0).unwrap(), 0);
        assert_eq!(layout.offset(0, 0, 0, 0).unwrap() as usize, COARSE);
        // SAFETY: reserve the whole chain and initially commit only the coarse mip.
        let at = unsafe { VirtualAlloc(std::ptr::null_mut(), COARSE + FINE, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!at.is_null());
        let commit = |offset, len, value| {
            // SAFETY: offset and len describe a page-aligned part of this reservation.
            let addr = at.wrapping_byte_add(offset);
            assert_eq!(unsafe { VirtualAlloc(addr, len, MEM_COMMIT, PAGE_READWRITE) }, addr);
            unsafe { std::ptr::write_bytes(addr.cast::<u8>(), value, len) };
        };
        commit(0, COARSE, 0x3b);
        let tex = make(at as usize, &desc, 0, None).expect("two mip private texture");
        tex.tracked_state.store(2, Ordering::Release);
        tex.min_viewed_mip.store(1, Ordering::Release);
        let out = m.new_buffer(COARSE + FINE).expect("readback");
        let previous_contents = 0x57;
        // SAFETY: this shared buffer holds both mips. Seed the GPU allocation
        // before its first refresh so its initial heap contents are irrelevant.
        unsafe { std::ptr::write_bytes(out.cpu as *mut u8, previous_contents, COARSE + FINE) };
        let read = |frame: u64| {
            let mut stream = Stream::default();
            if frame == 1 {
                stream.upload(out.handle, 0, 512, COARSE as u64, tex.handle, 1, 0, [0; 3], [128, 128, 1]);
                stream.upload(out.handle, COARSE as u64, 1024, FINE as u64, tex.handle, 0, 0, [0; 3], [256, 256, 1]);
            }
            let initial_commands = stream.commands();
            let staging = tex.refresh(frame, &mut stream);
            let upload = stream.commands() > initial_commands;
            stream.download(tex.handle, 1, 0, [0; 3], [128, 128, 1], out.handle, 0, 512, COARSE as u64);
            stream.download(tex.handle, 0, 0, [0; 3], [256, 256, 1], out.handle, COARSE as u64, 1024, FINE as u64);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            drop(staging);
            // SAFETY: both readbacks completed, and out owns this shared buffer.
            let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, COARSE + FINE) };
            (upload, bytes.to_vec())
        };
        let errors = m.errors();
        let (uploaded, picture) = read(1);
        assert_eq!(uploaded, full_texture_check());
        let first = if full_texture_check() { 0x3b } else { previous_contents };
        assert!(picture[..COARSE].iter().all(|&v| v == first));
        assert!(picture[COARSE..].iter().all(|&v| v == previous_contents));
        // Expose mip zero before its final page is available. The kernel may
        // return a prefix. The first upload must never contain that prefix.
        tex.min_viewed_mip.store(0, Ordering::Release);
        tex.needs_mip_upload.store(true, Ordering::Release);
        commit(COARSE, FINE / 2, 0x78);
        let (changed, partial) = read(2);
        assert_eq!(changed, zero_unmapped());
        assert_eq!(partial[..COARSE], picture[..COARSE]);
        let missing = if zero_unmapped() { 0 } else { previous_contents };
        assert!(partial[COARSE..].iter().all(|&v| v == missing));
        commit(COARSE + FINE / 2, FINE / 2, 0x82);
        let (changed, picture) = read(3);
        assert!(changed);
        assert!(picture[..COARSE].iter().all(|&v| v == 0x3b));
        assert!(picture[COARSE..COARSE + FINE / 2].iter().all(|&v| v == 0x78));
        assert!(picture[COARSE + FINE / 2..].iter().all(|&v| v == 0x82));
        let (changed, stable) = read(4);
        assert!(!changed && stable == picture);
        // SAFETY: this page-aligned range is inside the test's reservation.
        assert_ne!(unsafe { VirtualFree(at.wrapping_byte_add(COARSE), FINE / 2, MEM_DECOMMIT) }, 0);
        let (changed, partially_unmapped) = read(5);
        assert!(!changed && partially_unmapped == picture);
        assert_eq!(m.errors(), errors);
        m.release(out.handle);
        drop(tex);
        crate::object::release_ref(resource);
        // SAFETY: the texture is dropped and every submitted transfer has completed.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn untracked_texture_refresh_detects_writes_between_checksum_samples() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED untracked texture readback: no Metal bridge");
            return;
        };
        let resource = crate::resource::test_texture(64, 64, 28, 1);
        let (memory, desc) = crate::resource::texture_memory(resource).unwrap();
        let src = memory.cast_mut();
        let n = 64 * 64 * 4;
        // SAFETY: the test owns this committed 64-by-64 RGBA8 linear texture.
        unsafe { std::ptr::write_bytes(src, 0x55, n) };
        let tex = make(src as usize, &desc, 0, None).expect("private texture");
        // Exercise the fallback used by a texture outside the write-watch range.
        tex.tracked_state.store(2, Ordering::Release);
        let out = m.new_buffer(n).expect("readback");
        let inspect = |frame| {
            let mut stream = Stream::default();
            let staging = tex.refresh(frame, &mut stream);
            let uploaded = !stream.is_empty();
            stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], out.handle, 0, 256, n as u64);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            drop(staging);
            // SAFETY: the completed readback contains n bytes.
            let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, n) }.to_vec();
            (uploaded, bytes)
        };
        let err = m.errors();
        let (first_upload, first) = inspect(1);
        assert!(first_upload);
        assert_eq!(first, vec![0x55; n]);
        // The legacy check only reads bytes 0 through 7 of each 256-byte span.
        for pos in [9, 254, 511, n - 1] {
            // SAFETY: the test owns these in-range bytes, and the last submit is done.
            unsafe { src.add(pos).write(0x6a) };
        }
        let (changed, second) = inspect(2);
        let mut expected = first;
        if full_texture_check() {
            for pos in [9, 254, 511, n - 1] {
                expected[pos] = 0x6a;
            }
        }
        assert_eq!(changed, full_texture_check());
        assert_eq!(second, expected);
        let (repeated_upload, repeated) = inspect(3);
        assert!(!repeated_upload);
        assert_eq!(repeated, second);
        assert_eq!(m.errors(), err);
        m.release(out.handle);
    }

    #[test]
    fn viewed_batch_preserves_overlaps_and_retries_an_uploading_texture() {
        let name = "viewed_batch_preserves_overlaps_and_retries_an_uploading_texture";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let res = crate::resource::test_texture(64, 64, 28, 0);
        let (_, desc) = crate::resource::texture_memory(res).expect("test texture");
        let len = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.size as usize;
        assert!(len > 256);
        let pool = crate::watch::tests::pool((len + 256).div_ceil(crate::watch::PAGE));
        let textures = [pool, pool + 256].map(|addr| {
            let t = Arc::new(make(addr, &desc, 0, None).expect("Metal test texture"));
            assert!(t.ensure_tracked());
            t.tried.store(true, Ordering::Relaxed);
            t
        });

        let mut work = Vec::new();
        take_dirty_together(textures.to_vec(), 1, &mut work);
        assert_eq!(work.len(), 2);
        for (dw, t) in work.drain(..).zip(&textures) {
            assert!(Arc::ptr_eq(&dw.tex, t));
            assert_eq!(dw.copy, [(t.memory, t.memory + len)]);
            assert!(dw.zero.is_empty());
        }
        // Both trackers saw the first take. A subsequent write to their
        // shared physical page must reach both, even if one is still uploading.
        textures[0].uploading.store(false, Ordering::Release);
        textures[1].needs_mip_upload.store(true, Ordering::Release);
        // SAFETY: the byte lies in both texture ranges in our write-watched pool.
        unsafe { ((pool + 256) as *mut u8).write_volatile(7) };
        take_dirty_together(textures.to_vec(), 2, &mut work);
        assert_eq!(work.len(), 1);
        assert!(Arc::ptr_eq(&work[0].tex, &textures[0]));
        work.clear();
        assert!(textures[1].needs_mip_upload.load(Ordering::Acquire));
        textures[1].uploading.store(false, Ordering::Release);
        take_dirty_together(textures.to_vec(), 3, &mut work);
        assert_eq!(work.len(), 1);
        assert!(Arc::ptr_eq(&work[0].tex, &textures[1]));
        assert_eq!(work[0].copy, [(pool + 256, (pool + crate::watch::PAGE).min(pool + 256 + len))]);
        assert!(!textures[1].needs_mip_upload.load(Ordering::Acquire));
        drop(work);
        drop(textures);
        crate::watch::tests::free(pool);
    }

    /// `VICTORY_WATCH_TAKE_MANY`: textures taken
    /// together upload what each alone would: both at first, none while
    /// their memory stays the same, then the one the title wrote, though
    /// both lie on the 64 KiB block the write opened.
    #[test]
    fn textures_taken_together_upload_what_each_alone_would() {
        let name = "textures_taken_together_upload_what_each_alone_would";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        const BYTES: usize = 64 * 64 * 4;
        let res = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
        let (_, desc) = crate::resource::texture_memory(res).expect("test texture desc");
        // Side by side in one block of a write-watched pool, as the runtime's.
        let pool = crate::watch::tests::pool(1);
        // SAFETY: the pool's first 32 KiB.
        let texels = unsafe { std::slice::from_raw_parts_mut(pool as *mut u8, 2 * BYTES) };
        for (i, b) in texels.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        let texs: Vec<Arc<MetalTexture>> =
            [pool, pool + BYTES].iter().map(|&at| Arc::new(make(at, &desc, 0, None).expect("Metal texture"))).collect();
        // The textures (by index) a round uploaded.
        let round = |frame: u64| -> Vec<usize> {
            let mut work = Vec::new();
            take_dirty_together(texs.clone(), frame, &mut work);
            let (mut cmds, mut batch, mut uploaded) = (Vec::new(), StagingBatch::default(), Vec::new());
            for dw in &work {
                let before = cmds.len();
                dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                if cmds.len() > before {
                    uploaded.extend(texs.iter().position(|t| Arc::ptr_eq(t, &dw.tex)));
                }
            }
            let mut stream = Stream::default();
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            let staging = batch.finish();
            if !stream.is_empty() {
                let serial = m.submit(&mut stream).expect("submit");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            }
            drop(staging);
            uploaded.sort_unstable();
            uploaded
        };
        let errors = m.errors();
        assert_eq!(round(1), [0, 1], "the first look uploads both");
        assert!(texs.iter().all(|t| t.tracked_state.load(Ordering::Acquire) == 1), "both are tracked");
        assert!(round(1).is_empty(), "once a frame");
        assert!(round(2).is_empty(), "not again while the memory is the same");
        // SAFETY: a byte of the second texture.
        unsafe { ((pool + BYTES + 256) as *mut u8).write_volatile(0xa5) };
        assert_eq!(round(3), [1], "the one that was written, alone");
        assert!(round(4).is_empty());
        // What the second texture holds now.
        // SAFETY: a fresh allocation of ours.
        let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!out.is_null());
        let w = m.wrap(out, 1 << 16).expect("wrapped");
        let mut s = Stream::default();
        s.download(texs[1].handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: `out` holds 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out, BYTES) }, &texels[BYTES..], "the Metal texture holds the title's texels");
        assert_eq!(m.errors(), errors);
        m.release(w.handle);
        drop(texs);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
        crate::watch::tests::free(pool);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0, None).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.get();
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.get(), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn page_ready_for_hash_requires_every_active_intersecting_subresource() {
        // Three subresources sharing one 64 KiB page: mip 0 [0..16384), mip 1 [16384..20480), mip 2 [20480..22528).
        let spans = [(0usize, 16384usize), (16384, 20480), (20480, 22528)];
        let span = |s: usize| spans[s];
        // All uploaded, none failed -> ready.
        assert!(page_ready_for_hash(0, 65536, 3, 3, 0, &[10, 20, 30], &[], span));
        // One intersecting mip still un-uploaded (hash == 0) -> NOT ready.
        assert!(!page_ready_for_hash(0, 65536, 3, 3, 0, &[0, 20, 30], &[], span));
        // One intersecting mip failed -> NOT ready.
        assert!(!page_ready_for_hash(0, 65536, 3, 3, 0, &[10, 20, 30], &[2], span));
        // Dropped top mip (drop=1) does not block mips 1..2 on the shared page.
        assert!(page_ready_for_hash(0, 65536, 3, 3, 1, &[0, 20, 30], &[], span));
        // Page with no intersecting active subresources -> NOT ready.
        assert!(!page_ready_for_hash(32768, 65536, 3, 3, 0, &[10, 20, 30], &[], span));
        // Empty page range or zero mips -> NOT ready.
        assert!(!page_ready_for_hash(0, 0, 3, 3, 0, &[10, 20, 30], &[], span));
        assert!(!page_ready_for_hash(0, 65536, 3, 0, 0, &[10, 20, 30], &[], span));
    }

    #[test]
    fn sub_page_coarse_mips_record_page_hashes_and_audit_detects_mutations() {
        let name = "sub_page_coarse_mips_record_page_hashes_and_audit_detects_mutations";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let page = crate::watch::PAGE;

        // 1) Multi-mip tiled BC7 texture (256x256, 8 mips): coarse mips are < 64 KiB
        // and share pages. Initial upload must populate page_hashes for every page,
        // and stale_pages (used by audit_pages) must catch a sub-page coarse-mip mutation.
        let bc_res = crate::resource::test_texture(256, 256, 98, 0);
        let (_, mut bc_desc) = crate::resource::texture_memory(bc_res).expect("BC7 desc");
        bc_desc.mip_levels = 8;
        let bc_layout = crate::resource::texture_layout(&bc_desc).expect("BC7 layout").planes[0].layout.clone();
        let bc_mem = crate::watch::tests::pool((bc_layout.size as usize).div_ceil(page));
        // SAFETY: own write-watched pool covering `bc_layout.size` bytes.
        unsafe {
            let s = std::slice::from_raw_parts_mut(bc_mem as *mut u8, bc_layout.size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(29) ^ (i >> 4)) | 1) as u8;
            }
        }
        let bc_tex = make(bc_mem, &bc_desc, 0, None).expect("Metal BC7 texture");
        assert!(bc_tex.ensure_tracked());
        let coarse_sub = (0..bc_tex.spans.len())
            .find(|&s| {
                let (a, b) = bc_tex.spans[s];
                b > a && b - a < page
            })
            .expect("BC7 8-mip texture must have sub-page coarse mips");
        let mut stream = Stream::default();
        let staging = bc_tex.refresh(100, &mut stream);
        assert!(staging.is_some());
        drop(staging);
        let page_count = {
            let st = bc_tex.state.lock().unwrap();
            assert!(!st.page_hashes.is_empty());
            assert!(
                st.page_hashes.iter().all(|&h| h != 0),
                "every page including sub-page coarse mips must have a non-zero page hash: {:?}",
                st.page_hashes
            );
            st.page_hashes.len()
        };
        let mut scratch = Vec::new();
        let (stale_clean, compared, _) = bc_tex.stale_pages(&mut scratch).expect("audit after initial upload");
        assert_eq!(compared, page_count);
        assert!(stale_clean.is_empty(), "unchanged texture must report no stale pages");

        // Mutate a byte inside the sub-page coarse mip and verify audit detects it.
        let target_addr = bc_mem + bc_tex.spans[coarse_sub].0;
        // SAFETY: `target_addr` lies inside our write-watched allocation.
        unsafe {
            let p = target_addr as *mut u8;
            p.write_volatile(p.read_volatile() ^ 0xff);
        }
        let (stale_dirty, compared_dirty, _) = bc_tex.stale_pages(&mut scratch).expect("audit after coarse mutation");
        assert_eq!(compared_dirty, page_count);
        assert!(
            stale_dirty.iter().any(|&(lo, hi)| lo <= target_addr && target_addr < hi),
            "audit must detect mutation inside sub-page coarse mip {coarse_sub} at {target_addr:#x}; got {stale_dirty:?}"
        );
        drop(bc_tex);
        crate::object::release_ref(bc_res);
        crate::watch::tests::free(bc_mem);

        // 2) Shared page safety: 64x64 RGBA8 with 2 mips (both fit in one 64 KiB page).
        // When only mip 1 is uploaded (`min_viewed_mip = 1`), page_hashes[0] MUST remain 0
        // because mip 0 on the same page is not uploaded yet; once mip 0 uploads too,
        // page_hashes[0] becomes non-zero and audit detects mutations on either mip.
        let sh_res = crate::resource::test_texture(64, 64, 28, 1);
        let (_, mut sh_desc) = crate::resource::texture_memory(sh_res).expect("RGBA8 desc");
        sh_desc.mip_levels = 2;
        let sh_layout = crate::resource::texture_layout(&sh_desc).expect("RGBA8 layout").planes[0].layout.clone();
        assert!(sh_layout.size as usize <= page, "both mips must share page 0");
        let sh_mem = crate::watch::tests::pool(1);
        // SAFETY: own 1-page write-watched pool.
        unsafe { std::ptr::write_bytes(sh_mem as *mut u8, 0x3c, sh_layout.size as usize) };
        let sh_tex = make(sh_mem, &sh_desc, 0, None).expect("Metal 2-mip RGBA8 texture");
        assert!(sh_tex.ensure_tracked());
        sh_tex.min_viewed_mip.store(1, Ordering::Release);
        let mut stream2 = Stream::default();
        let st1 = sh_tex.refresh(101, &mut stream2);
        assert!(st1.is_some());
        drop(st1);
        {
            let st = sh_tex.state.lock().unwrap();
            assert_eq!(st.hashes[0], 0, "mip 0 not yet uploaded");
            assert_ne!(st.hashes[1], 0, "mip 1 uploaded");
            assert_eq!(st.page_hashes[0], 0, "shared page must NOT be hashed while mip 0 is un-uploaded");
        }
        sh_tex.min_viewed_mip.store(0, Ordering::Release);
        sh_tex.needs_mip_upload.store(true, Ordering::Release);
        let st2 = sh_tex.refresh(102, &mut stream2);
        assert!(st2.is_some());
        drop(st2);
        {
            let st = sh_tex.state.lock().unwrap();
            assert_ne!(st.hashes[0], 0);
            assert_ne!(st.hashes[1], 0);
            assert_ne!(st.page_hashes[0], 0, "shared page must be hashed once all mips on it are uploaded");
        }
        let mip1_addr = sh_mem + sh_tex.spans[1].0;
        // SAFETY: `mip1_addr` lies inside our write-watched page.
        unsafe { (mip1_addr as *mut u8).write_volatile(0x99) };
        let (stale_sh, compared_sh, _) = sh_tex.stale_pages(&mut scratch).expect("audit after shared-page mutation");
        assert_eq!(compared_sh, 1);
        assert!(stale_sh.iter().any(|&(lo, hi)| lo <= mip1_addr && mip1_addr < hi));
        drop(sh_tex);
        crate::object::release_ref(sh_res);
        crate::watch::tests::free(sh_mem);
    }

    /// `VICTORY_FINAL_RANGES`: a texture whose bytes lie in a
    /// final range has no tracker and is taken once per generation, whatever
    /// is written there; a remapping has it looked at again; out of the range
    /// it is tracked as ever, and what was written meanwhile is found.
    #[test]
    fn a_texture_in_a_final_range_has_no_tracker_and_is_taken_once_per_generation() {
        let name = "a_texture_in_a_final_range_has_no_tracker_and_is_taken_once_per_generation";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let _turn = crate::finals::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::finals::clear_for_test();
        crate::finals::TEST_ON.store(true, Ordering::Release);
        const RGBA8_UNORM: u32 = 28;
        const BYTES: usize = 64 * 64 * 4;
        let res = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
        let (_, desc) = crate::resource::texture_memory(res).expect("test texture desc");
        // Side by side in one block of a write-watched pool: the first in a
        // final range, the second not.
        let pool = crate::watch::tests::pool(1);
        // SAFETY: the pool's first 32 KiB.
        let texels = unsafe { std::slice::from_raw_parts_mut(pool as *mut u8, 2 * BYTES) };
        for (i, b) in texels.iter_mut().enumerate() {
            *b = (i * 11 % 253) as u8;
        }
        let texs: Vec<Arc<MetalTexture>> =
            [pool, pool + BYTES].iter().map(|&at| Arc::new(make(at, &desc, 0, None).expect("Metal texture"))).collect();
        let tracked = texs[0].tracked_now(texs[0].layout.as_ref().expect("a layout"));
        assert!(tracked <= BYTES, "the first texture's bytes end before the second's");
        crate::finals::make(pool, pool + tracked);
        let round = |frame: u64, together: bool| -> Vec<usize> {
            let mut work = Vec::new();
            if together {
                take_dirty_together(texs.clone(), frame, &mut work);
            } else {
                work.extend(texs.iter().filter_map(|t| t.take_dirty(frame)));
            }
            let (mut cmds, mut batch, mut uploaded) = (Vec::new(), StagingBatch::default(), Vec::new());
            for dw in &work {
                let before = cmds.len();
                dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                if cmds.len() > before {
                    uploaded.extend(texs.iter().position(|t| Arc::ptr_eq(t, &dw.tex)));
                }
            }
            let mut stream = Stream::default();
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            let staging = batch.finish();
            if !stream.is_empty() {
                let serial = m.submit(&mut stream).expect("submit");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            }
            drop(staging);
            uploaded.sort_unstable();
            uploaded
        };
        let state = |i: usize| texs[i].tracked_state.load(Ordering::Acquire);
        let errors = m.errors();
        assert_eq!(round(1, true), [0, 1], "the first look uploads both");
        assert_eq!((state(0), state(1)), (FINAL, 1), "the one in the final range has no tracker");
        assert!(texs[0].tracked.lock().unwrap().is_none());
        assert!(round(2, true).is_empty() && round(3, false).is_empty(), "held, and nothing changed");
        // The title said it will not write there: a write is not looked for.
        // SAFETY: a byte of the first texture.
        unsafe { ((pool + 512) as *mut u8).write_volatile(0xa5) };
        assert!(round(4, true).is_empty() && round(5, false).is_empty(), "the final range is not asked about");
        assert!(!texs[0].final_stale());
        // The runtime mapped the range anew: looked at once more, and the
        // changed byte is found by the page's hash.
        crate::finals::remapped(pool, 1);
        assert!(texs[0].final_stale());
        assert_eq!(round(6, true), [0], "a new generation is taken once");
        assert!(round(7, false).is_empty());
        // Written by the layer: final no more, tracked as ever.
        // SAFETY: another byte of the first texture.
        unsafe { ((pool + 1024) as *mut u8).write_volatile(0x5a) };
        crate::finals::written(pool + 1024, 1, crate::finals::Ended::Written);
        assert_eq!(round(8, false), [0], "out of the range, what was written meanwhile is found");
        assert_eq!(state(0), 1, "and it has a tracker again");
        assert!(round(9, true).is_empty());
        // SAFETY: a byte of the first texture.
        unsafe { ((pool + 2048) as *mut u8).write_volatile(0x77) };
        assert_eq!(round(10, true), [0], "a write is seen again");
        // Placed again over it: the tracker goes.
        crate::finals::make(pool, pool + tracked);
        assert!(round(11, true).is_empty(), "taken for the new range, with nothing changed");
        assert_eq!(state(0), FINAL);
        assert_eq!(m.errors(), errors);
        crate::finals::TEST_ON.store(false, Ordering::Release);
        crate::finals::clear_for_test();
        drop(texs);
        crate::watch::tests::free(pool);
    }
}
