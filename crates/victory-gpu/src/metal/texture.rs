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
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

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
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Finest mip levels the title has that this texture leaves out
    /// (`VICTORY_METAL_TEX_MIP_DROP`, memory on small Macs): level `n` of the
    /// title is level `n - drop` here. `width`, `height` and `mips` stay the
    /// title's.
    pub(crate) drop: u32,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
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
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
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

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
pub(crate) fn evict_unused(frame: u64) {
    let stats = evict_stats();
    let limits = evict_limits();
    if limits.is_none() && !stats {
        return;
    }
    let (total_high, min_age, unused_high) = limits.unwrap_or((u64::MAX, u64::MAX, u64::MAX));
    let unused_low = unused_high / 4;
    let (live_b, unused_b, mut cands) = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { return };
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
                if frame.saturating_sub(lu) >= min_age {
                    cands.push((lu, k, t.memory, t.est_bytes));
                }
            }
        }
        (lb, ub, cands)
    };
    if std::env::var_os("VICTORY_METAL_MEMLOG").is_some() && frame.is_multiple_of(60) {
        tracing::info!(frame, live_mb = live_b >> 20, unused_mb = unused_b >> 20, cold = cands.len(), "metal textures: live slots / unused (evict_unused)");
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
    if limits.is_some() && (unused_b > unused_high || live_b + unused_b > total_high) && !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        {
            let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for (_, k, mem, sz) in cands {
                    if rem_unused <= unused_low && live_b + rem_unused <= total_high {
                        break;
                    }
                    let ok = m.get(&k).is_some_and(|t| {
                        !t.target
                            && t.live_slots.load(Ordering::Acquire) == 0
                            && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= min_age
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        rem_unused = rem_unused.saturating_sub(sz);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
        }
        if stats && !evicted.is_empty() {
            EVICT_COUNTS[0].fetch_add(evicted.len() as u64, Ordering::Relaxed);
            EVICT_COUNTS[1].fetch_add(evicted.iter().map(|t| t.est_bytes).sum::<u64>(), Ordering::Relaxed);
            let mut ev = EVICTED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let m = ev.get_or_insert_with(HashMap::new);
            for (_, k) in &by_remove {
                m.insert(*k, frame);
            }
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        drop(evicted);
    }
}
/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<Arc<MetalTexture>>> = RwLock::new(Vec::new());
/// Textures needing an upload before the submission that samples them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether a texture requests a refresh before the next submission.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

fn queue_upload(t: &Arc<MetalTexture>) {
    if t.layout.is_none() || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let mut pending = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
    if !t.upload_queued.swap(true, Ordering::Relaxed) {
        pending.push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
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
        for t in viewed.iter() {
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
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev {
        t.needs_mip_upload.store(true, Ordering::Release);
        queue_upload(t);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) {
    if !t.target {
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
                viewed.push(t.clone());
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
        if !t.tried.load(Ordering::Acquire) || t.needs_mip_upload.load(Ordering::Acquire) {
            queue_upload(t);
        }
    }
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

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target {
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
    for t in take_uploads() {
        if let Some(dw) = t.take_requested(frame) {
            work.push(dw);
        }
    }
    record_work(work, stream)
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
    for t in take_uploads() {
        if let Some(dw) = t.take_requested(frame) {
            work.push(dw);
        }
    }
    let written: Vec<Arc<MetalTexture>> = {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        viewed
            .iter()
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

/// Take a consecutive prefix of already attached, previously uploaded textures.
/// No texture state changes until at least two trackers are pinned. A scalar
/// take can therefore handle the first remaining texture after any fallback.
fn take_viewed_batch(todo: &[Arc<MetalTexture>], frame: u64, work: &mut Vec<DirtyWork>) -> usize {
    use crate::watch::{PAGE, Tracked};

    // Bound both the number of pinned trackers and the maximum pages in a
    // single global guard hold, including unaligned ends and overlapping views.
    const MAX_TEXTURES: usize = 16;
    const MAX_PAGES: usize = 256;
    let mut locked = Vec::new();
    let mut pages = 0;
    for t in todo.iter().take(MAX_TEXTURES) {
        if t.target || t.gpu_written.load(Ordering::Relaxed) || !t.tried.load(Ordering::Acquire)
            || t.tracked_state.load(Ordering::Acquire) != 1
        {
            break;
        }
        let Some(layout) = &t.layout else { break };
        let Some(end) = t.memory.checked_add(layout.size as usize) else { break };
        if end == t.memory || layout.mips.is_empty() || t.mips == 0 || t.depth_or_layers == 0 {
            break;
        }
        pages += end.div_ceil(PAGE) - t.memory / PAGE;
        if pages > MAX_PAGES {
            break;
        }
        // Never block for a second texture mutex. In particular, the same
        // tracker cannot enter twice. Attachment cannot change during the take.
        let Ok(guard) = t.tracked.try_lock() else { break };
        if guard.is_none() {
            break;
        }
        locked.push((guard, end));
    }
    if locked.len() < 2 {
        return 0;
    }

    let mut selected = Vec::with_capacity(locked.len());
    let mut requests = Vec::with_capacity(locked.len());
    for (i, (guard, end)) in locked.iter().enumerate() {
        let t = &todo[i];
        if t.gpu_written.load(Ordering::Relaxed) || !t.should_check(frame, false) {
            continue;
        }
        if !t.tried.load(Ordering::Acquire) || t.needs_mip_upload.load(Ordering::Acquire) {
            t.taken.store(UPLOAD_EPOCH.load(Ordering::Acquire), Ordering::Release);
        }
        let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
        let tracker = guard.as_ref().expect("pinned texture tracker");
        if mip_needed || !tracker.clean() {
            selected.push((i, mip_needed));
            requests.push((tracker, t.memory, *end));
        }
    }

    // Each result is clipped to its own texture and remains in request order.
    // take_many guards known aliases and keeps unguardable or busy pages dirty.
    if crate::stream_times::on() && !requests.is_empty() {
        crate::stream_times::texture_batch(requests.len());
    }
    for ((i, mip_needed), (copy, zero)) in selected.into_iter().zip(Tracked::take_many(&requests)) {
        let tex = &todo[i];
        if copy.is_empty() && zero.is_empty() && !mip_needed {
            continue;
        }
        if tex.claim_upload(mip_needed, || {
            let tracker = locked[i].0.as_ref().expect("pinned texture tracker");
            tracker.retry(&copy);
            tracker.retry(&zero);
        }) {
            work.push(DirtyWork { tex: tex.clone(), tracked: true, tried: true, copy, zero, sum: 0 });
        }
    }
    locked.len()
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
    let (todo, to_detach, audit_now): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = {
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
            let dead = viewed[i].live_slots.load(Ordering::Relaxed) == 0
                || viewed[i].gpu_written.load(Ordering::Relaxed);
            if dead {
                let t = viewed.swap_remove(i);
                t.listed.swap(false, Ordering::AcqRel);
                // Acquire live slots added before we cleared `listed`.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    t.listed.store(true, Ordering::Release);
                    viewed.push(t);
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            let t = &viewed[i];
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    } else if audit.is_some() {
                        audit_indices.push(i);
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
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            for k in 0..CHECKS_PER_FRAME.min(untracked_indices.len()) {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].clone());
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
                let t = &viewed[audit_indices[(start + k) % audit_indices.len()]];
                bytes += t.layout.as_ref().map_or(0, |l| l.size as usize);
                audit_now.push(t.clone());
                k += 1;
            }
            AUDIT_NEXT.store((start + k) % audit_indices.len(), Ordering::Relaxed);
        }
        (out, detach, audit_now)
    };
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // outside all descriptor/VIEWED locks so dead textures leave `GUARDS`.
    for t in to_detach {
        t.detach_tracked();
    }
    if let Some((_, fix)) = audit {
        audit_textures(audit_now, fix, frame);
    }
    let scanned = timed.map(|t0| (t0, std::time::Instant::now(), todo.len() as u64));
    // Phase 1 (single-threaded): attach trackers and take dirty pages without
    // spawning a multi-thread convoy on `watch::PROTECT_SYSCALL`.
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    static BATCH_TAKES: OnceLock<bool> = OnceLock::new();
    if *BATCH_TAKES.get_or_init(|| crate::switch::on("VICTORY_METAL_TEXTURE_BATCH_TAKE"))
        && crate::watch::take_many_allowed() && !crate::nmt_copies::counting()
    {
        let mut remaining = todo.as_slice();
        while let Some((first, rest)) = remaining.split_first() {
            let consumed = take_viewed_batch(remaining, frame, &mut work);
            if consumed == 0 {
                if let Some(dw) = first.take_dirty(frame) {
                    work.push(dw);
                }
                remaining = rest;
            } else {
                remaining = &remaining[consumed..];
            }
        }
        drop(todo);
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
    texture_of(memory as usize, &desc)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                note_taken_over(t, "a target or unordered resource at its memory");
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                note_taken_over(t, "a target or unordered resource at its memory");
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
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
    let t = Arc::new(make(memory, desc, more)?);
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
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

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64) -> Option<MetalTexture> {
    let m = super::metal()?;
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
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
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
    let drop = mip_drop(memory, desc, kind, samples, more, target, mips);
    let est_bytes = est_bytes >> (2 * drop);
    let made = m.texture(TextureArgs {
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
    })?;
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
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        upload_queued: AtomicBool::new(false),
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
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
    })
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

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        let size = if min_bytes <= CHUNK_BYTES {
            if let Some(raw) = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                return Some(Self { raw: Some(raw) });
            }
            CHUNK_BYTES
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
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
        if raw.len == CHUNK_BYTES {
            let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED_CHUNKS {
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
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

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
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        upload_queued: AtomicBool::new(false),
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
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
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
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let end = self.memory + layout.size as usize;
        let made = crate::watch::track(self.memory, layout.size as usize, true)
            .filter(|t| t.untracked(self.memory, end).is_empty());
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

    /// Drops this texture's write-watch tracker (called outside `VIEWED` / descriptor locks).
    fn detach_tracked(&self) {
        let old = {
            let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
            if self.tracked_state.load(Ordering::Relaxed) == 1 {
                self.tracked_state.store(0, Ordering::Release);
            }
            g.take()
        };
        drop(old);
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
                            hash_bytes(&tiled[off_lo..off_hi])
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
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
            let tex = make(mem, &desc, 0).expect("Metal 2-mip RGBA8 texture");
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
            let tex = Arc::new(make(memory, &desc, 0).expect("Metal texture"));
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
            let tex = make(memory, &desc, 0).unwrap();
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
        let t = make(memory, &desc, 0).unwrap();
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
        let t = make(memory, &desc, 0).unwrap();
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
        let tex = make(at as usize, &desc, 0).expect("two mip private texture");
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
        let tex = make(src as usize, &desc, 0).expect("private texture");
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
    fn viewed_batch_preserves_overlaps_and_retries_a_busy_texture() {
        let name = "viewed_batch_preserves_overlaps_and_retries_a_busy_texture";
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
            let t = Arc::new(make(addr, &desc, 0).expect("Metal test texture"));
            assert!(t.ensure_tracked());
            t.tried.store(true, Ordering::Relaxed);
            t
        });

        let mut work = Vec::new();
        let busy_tracker = textures[1].tracked.lock().unwrap();
        assert_eq!(take_viewed_batch(&textures, 1, &mut work), 0);
        assert_eq!(textures[0].checked.load(Ordering::Relaxed), u64::MAX);
        drop(busy_tracker);
        assert_eq!(take_viewed_batch(&textures, 1, &mut work), 2);
        assert_eq!(work.len(), 2);
        for (dw, t) in work.drain(..).zip(&textures) {
            assert!(Arc::ptr_eq(&dw.tex, t));
            assert_eq!(dw.copy, [(t.memory, t.memory + len)]);
            assert!(dw.zero.is_empty());
        }
        // Both trackers saw the first take. A subsequent write to their
        // shared physical page must reach both, even if one is still busy.
        textures[0].uploading.store(false, Ordering::Release);
        textures[1].needs_mip_upload.store(true, Ordering::Release);
        // SAFETY: the byte lies in both texture ranges in our write-watched pool.
        unsafe { ((pool + 256) as *mut u8).write_volatile(7) };
        assert_eq!(take_viewed_batch(&textures, 2, &mut work), 2);
        assert_eq!(work.len(), 1);
        assert!(Arc::ptr_eq(&work[0].tex, &textures[0]));
        work.clear();
        assert!(textures[1].needs_mip_upload.load(Ordering::Acquire));
        textures[1].uploading.store(false, Ordering::Release);
        assert_eq!(take_viewed_batch(&textures, 3, &mut work), 2);
        assert_eq!(work.len(), 1);
        assert!(Arc::ptr_eq(&work[0].tex, &textures[1]));
        assert_eq!(work[0].copy, [(pool + 256, (pool + crate::watch::PAGE).min(pool + 256 + len))]);
        assert!(!textures[1].needs_mip_upload.load(Ordering::Acquire));
        drop(work);
        drop(textures);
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
            let tex = make(mem as usize, &desc, 0).expect("Metal BC texture");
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
        let bc_tex = make(bc_mem, &bc_desc, 0).expect("Metal BC7 texture");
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
        let sh_tex = make(sh_mem, &sh_desc, 0).expect("Metal 2-mip RGBA8 texture");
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
}
