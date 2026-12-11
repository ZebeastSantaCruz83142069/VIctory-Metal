//! mac: a shader-visible title heap's Metal twin (`VICTORY_GPU=metal`): an
//! array of Apple's shader-converter descriptor entries (24 bytes: GPU
//! address, texture view id, metadata) in the title's slot order, in memory
//! of ours wrapped for the GPU. Translated shaders index it at the title's
//! slot positions, as they index the D3D12 path's host heap.
//!
//! Entries come from the views the title's records name (`view_at`): a
//! buffer or constant buffer is its range's GPU address (through the wraps
//! of title memory, `crate::metal::memory`) and size; a sampler, a Metal
//! sampler state (one per distinct description); a texture, its Metal
//! view's id.
//!
//! A view heap's twin also serves shaders that read title memory at
//! addresses they compute: after the title's slots, a pair of entries per
//! wrap and a page table naming them (`crate::metal::pages`), and the view
//! addresses (`victory_shader::emit`, "View addresses"), four dwords per
//! slot as the D3D12 path's host heap keeps them. Draws and dispatches with
//! no view heap bound use a twin of our own with no title slots ([`own`]).
//!
//! As translated shaders expect of the host's heaps (`victory_shader::emit`,
//! "Heap indices" and "Buffer views at computed heap indices"): a view
//! heap's twin has at least `HEAP_VIEWS` entries and a sampler heap's
//! `HEAP_SAMPLERS`, those past the title's slots and the pairs null (the
//! null raw views at `NULL_BUFFER_VIEW` and the index below among them), and
//! a view heap's twin keeps the view-stride table (root SRV `t255`), a dword
//! per index: the stride and integer kind of the buffer view there, 0 for
//! none. Without them shaders indexing the heap read past its end (wild
//! descriptors) and found no buffer view at computed indices.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::sync::{Arc, Mutex, RwLock, Weak};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::{VIEW_TAG, View, view_at};
use crate::metal::pages::{self, Ours, Table};
use crate::metal::{Handle, SamplerArgs};
use crate::object::This;

/// One entry, as the converter's runtime lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) gpu: u64,
    pub(crate) view: u64,
    pub(crate) metadata: u64,
}

/// Writes a 24-byte converter descriptor entry without exposing a torn
/// `(gpu, metadata)` pair to a concurrently executing GPU shader: zeroes
/// `metadata` first (bounds = 0), updates `view` and `gpu`, then publishes
/// the new `metadata`.
///
/// # Safety
/// `dst` must point to a valid, 8-byte-aligned `Entry` in writable memory.
pub(crate) unsafe fn write_entry(dst: *mut Entry, entry: Entry) {
    // SAFETY: `Entry` is `#[repr(C)]` of three `u64`s (8-byte aligned).
    let words = unsafe { &*(dst.cast::<[AtomicU64; 3]>()) };
    words[2].store(0, Ordering::Release);
    words[1].store(entry.view, Ordering::Release);
    words[0].store(entry.gpu, Ordering::Release);
    words[2].store(entry.metadata, Ordering::Release);
}

/// `VICTORY_METAL_VIEW_HOLD=1` (off by default; `count`: only counts; 9 Dec): a slot's new entry that views a
/// texture whose upload is not encoded yet (made at this submission, or a finer level than any uploaded that a view
/// now asks for) is not written into the heap at once while the GPU still has work queued: that work reads the slot
/// too, and sampled the new texture before its data reached it (black, or a level never uploaded, for a frame;
/// walking, a wall panel or a body went black for one frame, then sharp). The slot keeps its old entry, and the new
/// one is copied in on the GPU right after the submission's uploads ([`take_held`], `metal::queue::upload_viewed`).
/// A later write to a slot whose copy has not run yet goes the same way, so the slot's writes keep their order.
/// Every mode counts, every 300 frames: entries naming a texture still to upload while GPU work was queued (new
/// textures, finer levels), entries held, held behind an earlier hold, and copies made.
fn view_hold_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_VIEW_HOLD") {
            Ok(v) if v.trim() == "count" => 2,
            Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v.trim()))) => 1,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                count_only = mode == 2,
                "VICTORY_METAL_VIEW_HOLD: entries naming a texture still to upload are written on the GPU after its upload"
            );
        }
        mode
    })
}

/// A held entry: the heap (its address, entries buffer and entries), the slot and the entry; the texture it views,
/// if any, and the frame it was first held in (`VICTORY_METAL_VIEW_HOLD_ORDER`).
struct Held {
    handle: Handle,
    entries: usize,
    entry: Entry,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    since: u64,
}

/// An entry is copied after this many frames even if its texture's upload has not been taken.
const HELD_MAX_FRAMES: u64 = 2;

impl Held {
    /// Whether the texture's upload is in this stream or an earlier one: nothing is left to take.
    fn uploaded(&self) -> bool {
        self.texture.as_ref().is_none_or(|t| !crate::metal::texture::awaits_upload(t).0)
    }
}

/// `VICTORY_METAL_VIEW_HOLD_ORDER`, since the last line: slots written while an upload was taken and not queued, held
/// entries whose upload was not in the stream at hand, and of those the ones copied anyway.
static ORDER_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Held entries not yet in a submission, by (heap address, slot).
static HELD: Mutex<Option<HashMap<(usize, u32), Held>>> = Mutex::new(None);
static HAS_HELD: AtomicBool = AtomicBool::new(false);
/// Slots whose held entry's copy is in a submission, with the token that covers it.
static HELD_SLOTS: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);
/// The sizes of [`HELD`] and [`HELD_SLOTS`], each stored under its lock: both 0 skips the locks.
static HELD_N: AtomicUsize = AtomicUsize::new(0);
static SLOTS_N: AtomicUsize = AtomicUsize::new(0);
/// The token of a copy recorded but not yet in the submit queue: never finished.
const UNSUBMITTED: u64 = u64::MAX;
/// New textures and finer levels still to upload with GPU work queued, held, rewritten while held, held behind a
/// copy, copies.
static HOLD_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static HOLD_LOGGED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_METAL_VIEW_HOLD`: whether `entry` for slot `index` of heap `me` waits for the GPU (true: not written).
fn hold_entry(me: usize, handle: Handle, entries: *mut Entry, index: u32, entry: Entry, tex: Option<&Arc<crate::metal::texture::MetalTexture>>) -> bool {
    let mode = view_hold_mode();
    if mode == 0 {
        return false;
    }
    let (mut awaits, first) = tex.map_or((false, false), |t| crate::metal::texture::awaits_upload(t));
    let order = crate::metal::texture::hold_order_mode();
    let unqueued = !awaits && order != 0 && tex.is_some_and(|t| crate::metal::texture::upload_unqueued(t));
    let any = HELD_N.load(Ordering::Acquire) != 0 || SLOTS_N.load(Ordering::Acquire) != 0;
    if !awaits && !any && !unqueued {
        return false;
    }
    if any {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = held.as_mut().and_then(|m| m.get_mut(&(me, index))) {
            h.entry = entry;
            h.texture = tex.cloned();
            HOLD_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    let in_flight = any && {
        let slots = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots.as_ref().and_then(|m| m.get(&(me, index))).is_some_and(|&token| !crate::metal::queue::token_finished(token))
    };
    if unqueued && !crate::metal::queue::token_finished(crate::metal::queue::pending_token()) {
        ORDER_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        awaits = order == 1;
    }
    if !awaits && !in_flight {
        return false;
    }
    let busy = !crate::metal::queue::token_finished(crate::metal::queue::pending_token());
    if awaits && busy {
        HOLD_COUNTS[if first { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    }
    if mode == 2 || !(busy || in_flight) {
        return false;
    }
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let m = held.get_or_insert_with(HashMap::new);
    let held_entry = Held { handle, entries: entries as usize, entry, texture: tex.cloned(), since: crate::frame::current() };
    m.insert((me, index), held_entry);
    HELD_N.store(m.len(), Ordering::Release);
    HAS_HELD.store(true, Ordering::Release);
    HOLD_COUNTS[if in_flight { 4 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    true
}

/// Whether held entries wait for a submission ([`take_held`]).
pub(crate) fn has_held() -> bool {
    HAS_HELD.load(Ordering::Acquire)
}

/// The held entries' copies, recorded into `stream` after its uploads: their staging memory (released frames on
/// when dropped) and slots, for [`held_enqueued`].
pub(crate) struct HeldCopies {
    _staging: Ours,
    slots: Vec<(usize, u32)>,
}

/// `VICTORY_METAL_VIEW_HOLD`: records the held entries' copies into their heaps at the end of `stream` (the
/// submission's uploads), then a barrier. If no staging memory can be had, writes them now instead.
pub(crate) fn take_held(stream: &mut crate::metal::Stream) -> Option<HeldCopies> {
    if view_hold_mode() != 0 {
        let frame = crate::frame::current();
        let last = HOLD_LOGGED.load(Ordering::Relaxed);
        if frame >= last + 300 && HOLD_LOGGED.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            let c: Vec<u64> = HOLD_COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
            tracing::info!(
                "VICTORY_METAL_VIEW_HOLD frame {frame}: entries naming a texture still to upload with GPU work queued: {} new textures, {} finer levels; held {}, rewritten while held {}, held behind a copy {}, copies {}",
                c[0], c[1], c[2], c[3], c[4], c[5]
            );
            if crate::metal::texture::hold_order_mode() != 0 {
                let o: Vec<u64> = ORDER_COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
                tracing::info!(
                    "VICTORY_METAL_VIEW_HOLD_ORDER frame {frame}: slots written while an upload was taken and not queued {}, held entries ahead of their upload {}, copied anyway {}",
                    o[0], o[1], o[2]
                );
            }
        }
    }
    if SLOTS_N.load(Ordering::Acquire) != 0 {
        let mut slots = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = slots.as_mut() {
            m.retain(|_, t| !crate::metal::queue::token_finished(*t));
            SLOTS_N.store(m.len(), Ordering::Release);
        }
    }
    if !has_held() {
        return None;
    }
    // Drained and marked in flight under HELD's lock, so a write to one of these slots on another thread between
    // here and `held_enqueued` follows its copy instead of being overwritten by it.
    let held: Vec<((usize, u32), Held)> = {
        let mut h = HELD.lock().unwrap_or_else(|e| e.into_inner());
        HAS_HELD.store(false, Ordering::Release);
        let order = crate::metal::texture::hold_order_mode();
        let now = crate::frame::current();
        let held: Vec<((usize, u32), Held)> = h
            .as_mut()
            .map(|m| -> Vec<((usize, u32), Held)> {
                if order == 0 {
                    return m.drain().collect();
                }
                let mut take = Vec::with_capacity(m.len());
                let mut ahead = Vec::new();
                for (k, v) in m.iter() {
                    if v.uploaded() {
                        take.push(*k);
                    } else {
                        ahead.push((*k, now >= v.since + HELD_MAX_FRAMES));
                    }
                }
                ORDER_COUNTS[1].fetch_add(ahead.len() as u64, Ordering::Relaxed);
                for (k, old) in ahead {
                    // `count` copies them all, as without the switch.
                    if old || order == 2 {
                        if old {
                            ORDER_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                        }
                        take.push(k);
                    }
                }
                take.into_iter().filter_map(|k| m.remove(&k).map(|v| (k, v))).collect()
            })
            .unwrap_or_default();
        let left = h.as_ref().map_or(0, HashMap::len);
        HELD_N.store(left, Ordering::Release);
        if left != 0 {
            HAS_HELD.store(true, Ordering::Release);
        }
        if !held.is_empty() {
            let mut slots = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let m = slots.get_or_insert_with(HashMap::new);
            for (k, _) in &held {
                m.insert(*k, UNSUBMITTED);
            }
            SLOTS_N.store(m.len(), Ordering::Release);
        }
        held
    };
    if held.is_empty() {
        return None;
    }
    let size = std::mem::size_of::<Entry>();
    let Some(staging) = Ours::new((held.len() * size).next_multiple_of(1 << 16)) else {
        let _h = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for ((heap, index), h) in &held {
            // SAFETY: the heap's entries (a dropped heap's held entries are forgotten first, `forget_held`).
            unsafe { write_entry((h.entries as *mut Entry).add(*index as usize), h.entry) };
            if let Some(m) = slots.as_mut() {
                m.remove(&(*heap, *index));
            }
        }
        SLOTS_N.store(slots.as_ref().map_or(0, HashMap::len), Ordering::Release);
        return None;
    };
    let mut slots = Vec::with_capacity(held.len());
    for (i, ((heap, index), h)) in held.iter().enumerate() {
        // SAFETY: inside the staging memory of ours sized above.
        unsafe { staging.at.add(i * size).cast::<Entry>().write_unaligned(h.entry) };
        stream.copy((staging.handle(), (i * size) as u64), (h.handle, u64::from(*index) * size as u64), size as u64);
        slots.push((*heap, *index));
    }
    stream.barrier();
    HOLD_COUNTS[5].fetch_add(held.len() as u64, Ordering::Relaxed);
    Some(HeldCopies { _staging: staging, slots })
}

/// The held copies are in the submission `token` covers: later writes to their slots wait for it to run.
pub(crate) fn held_enqueued(copies: HeldCopies, token: u64) {
    let mut slots = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let m = slots.get_or_insert_with(HashMap::new);
    for k in copies.slots {
        // A later take_held may have marked the slot again (UNSUBMITTED): that copy comes after this one.
        if let Some(t) = m.get_mut(&k)
            && *t == UNSUBMITTED
        {
            *t = token;
        }
    }
    SLOTS_N.store(m.len(), Ordering::Release);
}

/// A heap going away: its held entries are dropped (their copies already in submissions write a buried buffer).
fn forget_held(me: usize) {
    if HELD_N.load(Ordering::Acquire) == 0 && SLOTS_N.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(m) = HELD.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.retain(|(h, _), _| *h != me);
        HELD_N.store(m.len(), Ordering::Release);
    }
    if let Some(m) = HELD_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.retain(|(h, _), _| *h != me);
        SLOTS_N.store(m.len(), Ordering::Release);
    }
}

/// Sentinel stored in `MetalHeap::keys` by [`forget_uses`] so `mirror` still
/// re-syncs a forgotten slot if the title later writes or clears it, while
/// clean unwritten null slots (`0`) can be skipped without locking.
const FORGOTTEN_KEY: u64 = u64::MAX;

/// Stripes of per-slot locks on [`MetalHeap`]: concurrent `mirror` calls
/// cannot tear `entries[index]` against `keys[index]`.
const SLOT_LOCKS: usize = 256;
/// Chunk size (`1 << WRAP_CHUNK_SHIFT` = 1,024 slots) used by [`USES`] so
/// per-slot buffer rewrites stay lock-free once their wrap is registered in the
/// chunk, while `forget_uses` only scans chunks that touched the gone wrap.
const WRAP_CHUNK_SHIFT: usize = 10;

/// Metadata collected while building one Metal heap entry (avoids TLS traffic).
#[derive(Default)]
struct SlotMeta {
    wrap_id: u64,
    null_view: u64,
    missed_va: u64,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    /// The first level of `texture`'s view, 3 for that or coarser.
    level: u8,
    /// `VICTORY_METAL_TEX_VIEW_LEVELS`: `texture` lacks a level its view names
    /// for now (`crate::metal::texture::take_deferred`): the slot is looked
    /// at again.
    revisit: bool,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    texback: Option<usize>,
    /// The texture the entry views, render targets too: a kept entry
    /// ([`VIEW_CACHE`]) is used only while it is not evicted.
    cache_owner: Option<Arc<crate::metal::texture::MetalTexture>>,
    /// A sampler's or a null view's entry: kept with no texture to check.
    cache_sampler: bool,
    /// `VICTORY_MIPS_ON_CARD`: the mip handle the entry is a
    /// view of (0: none). Such an entry is never kept: the handle's texture
    /// changes under it.
    mip: u64,
}

/// `VICTORY_METAL_VIEW_CACHE=1`: the entries made
/// of the title's table views of textures and of its samplers, kept by the
/// view's index and generation, so that a slot given a view made before is
/// written without `VIEWS`, the resources' references, the texture lookup,
/// the texture's view map or `SAMPLERS`. An entry holds its textures weakly
/// and is not used once one is evicted ([`MetalTexture::is_evicted`]);
/// [`forget_cached_views`] drops the entries of the views the title let go.
/// Entries of buffers (whose wraps come and go), of views waiting on a
/// wrap or on a texture's finer levels, and of `texback` views are not
/// kept.
fn view_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_VIEW_CACHE");
        if on {
            tracing::info!("VICTORY_METAL_VIEW_CACHE=1: entries of texture and sampler views are kept by view index");
        }
        on
    })
}

const VIEW_CACHE_SHARDS: usize = 64;

/// An entry kept, and what writing it into a slot needs.
struct CachedMetalView {
    generation: u32,
    sampler: bool,
    entry: Entry,
    words: [u32; 4],
    stride_val: u32,
    null_view: u64,
    level: u8,
    owner: Option<Weak<crate::metal::texture::MetalTexture>>,
    texture: Option<Weak<crate::metal::texture::MetalTexture>>,
    depth: Option<(Weak<crate::metal::texture::MetalTexture>, bool)>,
}

/// A kept entry whose textures are all still live.
struct ResolvedCachedView {
    entry: Entry,
    words: [u32; 4],
    stride_val: u32,
    null_view: u64,
    level: u8,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
}

/// Kept entries by view index: shard `i % 64`, place `i / 64`.
static VIEW_CACHE: [RwLock<Vec<Option<CachedMetalView>>>; VIEW_CACHE_SHARDS] =
    [const { RwLock::new(Vec::new()) }; VIEW_CACHE_SHARDS];
/// Diagnostics: slots written from a kept entry, and slots that looked for one and made theirs.
static VIEW_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static VIEW_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Slots written from a kept entry and slots that made theirs, since the last call.
pub(crate) fn take_view_cache_counts() -> (u64, u64) {
    (VIEW_CACHE_HITS.swap(0, Ordering::Relaxed), VIEW_CACHE_MISSES.swap(0, Ordering::Relaxed))
}

fn resolve_cached_entry(cached: &CachedMetalView, sampler: bool, frame: u64) -> Option<ResolvedCachedView> {
    if cached.sampler != sampler {
        return None;
    }
    let live = |w: &Weak<crate::metal::texture::MetalTexture>| w.upgrade().filter(|t| !t.is_evicted());
    if let Some(w) = &cached.owner {
        live(w)?.touch(frame);
    }
    let texture = match &cached.texture {
        Some(w) => Some(live(w)?),
        None => None,
    };
    let depth = match &cached.depth {
        Some((w, unordered)) => Some((live(w)?, *unordered)),
        None => None,
    };
    Some(ResolvedCachedView {
        entry: cached.entry,
        words: cached.words,
        stride_val: cached.stride_val,
        null_view: cached.null_view,
        level: cached.level,
        texture,
        depth,
    })
}

fn lookup_view_cache(i: u32, generation: u32, sampler: bool, frame: u64) -> Option<ResolvedCachedView> {
    let shard = VIEW_CACHE[(i as usize) & (VIEW_CACHE_SHARDS - 1)].read().unwrap_or_else(|e| e.into_inner());
    let cached = shard.get((i as usize) >> 6)?.as_ref()?;
    if cached.generation != generation {
        return None;
    }
    resolve_cached_entry(cached, sampler, frame)
}

/// Keeps entries made by [`MetalHeap::write_view_in_stripe`], each with its
/// record's index and generation: table views' in [`VIEW_CACHE`] (unless a
/// view was let go since `forgot_before`), placed views' in [`PLACED_CACHE`].
fn keep_cached(entries: &mut Vec<(u32, u32, CachedMetalView)>, forgot_before: u64) {
    if entries.is_empty() {
        return;
    }
    let mut table = Vec::with_capacity(entries.len());
    let mut placed = Vec::new();
    for (i, generation, c) in entries.drain(..) {
        if super::inline::kind(generation) == 0 {
            table.push((i, c));
        } else {
            placed.push((u64::from(generation) << 32 | u64::from(i), c));
        }
    }
    insert_view_cache_batch(&mut table, forgot_before);
    insert_placed_cache_batch(&mut placed);
}

/// Keeps `entries`, unless a view was let go since `forgot_before`
/// (`super::views_forgot`): one of them may be stale.
fn insert_view_cache_batch(entries: &mut Vec<(u32, CachedMetalView)>, forgot_before: u64) {
    if entries.is_empty() || super::views_forgot() != forgot_before {
        entries.clear();
        return;
    }
    entries.sort_unstable_by_key(|(i, _)| (*i as usize) & (VIEW_CACHE_SHARDS - 1));
    let mut it = std::mem::take(entries).into_iter().peekable();
    while let Some(&(first, _)) = it.peek() {
        let s = (first as usize) & (VIEW_CACHE_SHARDS - 1);
        let mut shard = VIEW_CACHE[s].write().unwrap_or_else(|e| e.into_inner());
        if super::views_forgot() != forgot_before {
            return;
        }
        while let Some((i, cached)) = it.next_if(|(i, _)| (*i as usize) & (VIEW_CACHE_SHARDS - 1) == s) {
            let place = (i as usize) >> 6;
            if shard.len() <= place {
                shard.resize_with(place + 1, || None);
            }
            shard[place] = Some(cached);
        }
    }
}

/// `VICTORY_METAL_PLACED_CACHE=1` (with
/// `VICTORY_METAL_VIEW_CACHE=1`): the entries of texture views named whole
/// in their records (`super::inline::PLACED`: a view shape and an address),
/// kept by the record's 64 bits, which say all of the view. A shard that
/// grows past [`PLACED_CACHE_CAP`] drops the entries of evicted textures,
/// and all of them past twice that.
fn placed_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = view_cache_on() && crate::switch::on("VICTORY_METAL_PLACED_CACHE");
        if on {
            tracing::info!("VICTORY_METAL_PLACED_CACHE=1: entries of placed texture views are kept by record");
        }
        on
    })
}

const PLACED_CACHE_CAP: usize = 2048;

/// One shard of [`PLACED_CACHE`]: its entries, and the size past which
/// the next insert walks them for evicted owners.
struct PlacedShard {
    entries: HashMap<u64, CachedMetalView>,
    prune_above: usize,
}

impl PlacedShard {
    fn new() -> Self {
        Self { entries: HashMap::new(), prune_above: PLACED_CACHE_CAP }
    }

    /// Past `prune_above`, drops the entries of evicted textures, and all
    /// of them past twice [`PLACED_CACHE_CAP`]. With
    /// `amortize` ([`amortize_placed_sweeps`]): when most owners are still
    /// live the shard is walked again only after it grows by a quarter of
    /// the cap (lookups check their own owner on every hit), not on every
    /// insert batch past the cap.
    fn trim(&mut self, amortize: bool) {
        if self.entries.len() <= self.prune_above {
            return;
        }
        let started = crate::metal::queue::stats_timing_on().then(std::time::Instant::now);
        self.entries.retain(|_, v| v.owner.as_ref().is_none_or(|w| w.upgrade().is_some_and(|t| !t.is_evicted())));
        if self.entries.len() > PLACED_CACHE_CAP * 2 {
            self.entries.clear();
        }
        if amortize {
            self.prune_above = (self.entries.len() + PLACED_CACHE_CAP / 4).clamp(PLACED_CACHE_CAP, PLACED_CACHE_CAP * 2);
        }
        PLACED_SWEEPS.fetch_add(1, Ordering::Relaxed);
        if let Some(started) = started {
            PLACED_SWEEP_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// `VICTORY_METAL_AMORTIZE_VIEW_PRUNE=1`: a placed
/// cache shard past its cap is swept again only after it grows.
fn amortize_placed_sweeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_AMORTIZE_VIEW_PRUNE");
        if on {
            tracing::info!("VICTORY_METAL_AMORTIZE_VIEW_PRUNE=1: a placed view cache shard is swept again only after it grows");
        }
        on
    })
}

/// Kept entries of placed texture views, by record key.
static PLACED_CACHE: [RwLock<Option<PlacedShard>>; VIEW_CACHE_SHARDS] = [const { RwLock::new(None) }; VIEW_CACHE_SHARDS];
/// Sweeps of [`PLACED_CACHE`] shards, and their CPU time (ns, with `VICTORY_METAL_STATS`).
static PLACED_SWEEPS: AtomicU64 = AtomicU64::new(0);
static PLACED_SWEEP_NS: AtomicU64 = AtomicU64::new(0);

/// The placed cache's sweeps and their time (ns) since the last call.
pub(crate) fn take_placed_sweeps() -> (u64, u64) {
    (PLACED_SWEEPS.swap(0, Ordering::Relaxed), PLACED_SWEEP_NS.swap(0, Ordering::Relaxed))
}

fn placed_shard(key: u64) -> usize {
    ((key ^ (key >> 16) ^ (key >> 33)) as usize) & (VIEW_CACHE_SHARDS - 1)
}

fn lookup_placed_cache(key: u64, frame: u64) -> Option<ResolvedCachedView> {
    let shard = PLACED_CACHE[placed_shard(key)].read().unwrap_or_else(|e| e.into_inner());
    resolve_cached_entry(shard.as_ref()?.entries.get(&key)?, false, frame)
}

fn insert_placed_cache_batch(entries: &mut Vec<(u64, CachedMetalView)>) {
    if entries.is_empty() {
        return;
    }
    entries.sort_unstable_by_key(|(k, _)| placed_shard(*k));
    let mut it = std::mem::take(entries).into_iter().peekable();
    while let Some(&(first, _)) = it.peek() {
        let s = placed_shard(first);
        let mut shard = PLACED_CACHE[s].write().unwrap_or_else(|e| e.into_inner());
        let shard = shard.get_or_insert_with(PlacedShard::new);
        while let Some((k, cached)) = it.next_if(|(k, _)| placed_shard(*k) == s) {
            shard.entries.insert(k, cached);
        }
        shard.trim(amortize_placed_sweeps());
    }
}

/// Drops the kept entries of the view indices `descriptor::forget` let go.
pub(crate) fn forget_cached_views(indices: &[u32]) {
    if indices.is_empty() || !view_cache_on() {
        return;
    }
    let mut sorted = indices.to_vec();
    sorted.sort_unstable_by_key(|&i| (i as usize) & (VIEW_CACHE_SHARDS - 1));
    for run in sorted.chunk_by(|a, b| (*a as usize) & (VIEW_CACHE_SHARDS - 1) == (*b as usize) & (VIEW_CACHE_SHARDS - 1)) {
        let mut shard = VIEW_CACHE[(run[0] as usize) & (VIEW_CACHE_SHARDS - 1)].write().unwrap_or_else(|e| e.into_inner());
        for &i in run {
            if let Some(place) = shard.get_mut((i as usize) >> 6) {
                *place = None;
            }
        }
    }
}

/// A title heap's Metal twin.
pub(crate) struct MetalHeap {
    sampler: bool,
    count: u32,
    entries: *mut Entry,
    bytes: usize,
    handle: Handle,
    /// The record key each slot was made from (generation << 32 | index;
    /// 0: null or never made).
    keys: Box<[AtomicU64]>,
    /// The wrap instance id currently referenced by each slot (0 if none),
    /// and the stand-in texture buffer id used if that wrap is forgotten.
    slot_wraps: Box<[AtomicU64]>,
    slot_nulls: Box<[AtomicU64]>,
    /// Diagnostics: [`SlotMeta::level`] of each slot that shows a texture.
    slot_levels: Box<[std::sync::atomic::AtomicU8]>,
    /// Per-chunk 8-entry lock-free cache of `wrap_id`s already registered in
    /// [`USES`] for `(self, chunk)` (`Release`-stored only after `USES` insert).
    chunk_seen: Box<[[AtomicU64; 8]]>,
    /// Per-slot stripe locks guarding `entries`/`addresses`/`strides`/`keys`
    /// and the currently-bound CPU-fed texture per slot (for `live_slots`).
    slot_locks: Box<[Mutex<HashMap<u32, Arc<crate::metal::texture::MetalTexture>>>]>,
    /// Lock-free bitset mirroring keys in `slot_locks` so non-texture slots skip HashMap lookup.
    tex_bits: Box<[AtomicU64]>,
    /// The frame of the last whole scan.
    scanned: AtomicU64,
    /// Slots made null by [`forget_uses`] waiting to be re-mirrored once new
    /// wraps arrive, and the wrap epoch when we last checked them.
    forgotten: Mutex<Vec<u32>>,
    forgotten_epoch: AtomicU64,
    /// A view heap's page table, view addresses and view marks.
    memory: Option<(Arc<Table>, Ours, Ours)>,
    /// A view heap's view-stride table.
    strides: Option<Ours>,
    /// Slots currently viewing a depth/stencil texture: `(texture, unordered)`.
    depth_slots: RwLock<HashMap<u32, (Arc<crate::metal::texture::MetalTexture>, bool)>>,
    /// Lock-free bitset mirroring keys in `depth_slots` so non-depth slots skip locking.
    depth_bits: Box<[AtomicU64]>,
    /// Slots holding an unordered view of a texture kind named by `crate::texback`.
    texback_slots: RwLock<HashMap<u32, usize>>,
    /// Lock-free bitset mirroring keys in `texback_slots`.
    texback_bits: Box<[AtomicU64]>,
    /// Slots with entries the GPU has yet to write ([`MetalHeap::set`]).
    late_bits: Box<[AtomicU64]>,
}

// SAFETY: the entries are plain memory written slot by slot; the handle is a
// retained Metal object.
unsafe impl Send for MetalHeap {}
// SAFETY: as above.
unsafe impl Sync for MetalHeap {}

impl MetalHeap {
    /// Snapshot of the descriptor currently mirrored at `index`. Used in
    /// selected pipeline diagnostics after its table has been synchronized.
    pub(crate) fn diagnostic_entry(&self, index: u32) -> Option<(u64, u64, Entry)> {
        if index >= self.count {
            return None;
        }
        let index = index as usize;
        let _stripe = self.slot_locks[(index >> 8) & (SLOT_LOCKS - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: The index is in the live entries array. Read atomically
        // because a slot can also be maintained by the wrap retirement path.
        let words = unsafe { &*self.entries.add(index).cast::<[AtomicU64; 3]>() };
        Some((
            self.keys[index].load(Ordering::Acquire),
            self.slot_wraps[index].load(Ordering::Acquire),
            Entry {
                gpu: words[0].load(Ordering::Acquire),
                view: words[1].load(Ordering::Acquire),
                metadata: words[2].load(Ordering::Acquire),
            },
        ))
    }

    /// A twin of `count` slots, all null. Returned in `Arc` so its address is
    /// fixed in memory before any slot registers itself in [`USES`].
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Arc<MetalHeap>> {
        let m = crate::metal::metal()?;
        // A view heap's pairs after its slots (`crate::metal::pages`), below
        // the null views; at least as many entries as shaders may index.
        let (views, samplers) = (victory_shader::emit::HEAP_VIEWS as usize, victory_shader::emit::HEAP_SAMPLERS as usize);
        let entries_count = if sampler {
            (count as usize).max(samplers)
        } else {
            let pairs_end = count as usize + pages::PAIR_ENTRIES as usize;
            if pairs_end > victory_shader::emit::NULL_BUFFER_VIEW as usize - 1 {
                tracing::warn!(count, "metal: a view heap too large for its pairs below the null views");
            }
            pairs_end.max(views)
        };
        let bytes = (entries_count * size_of::<Entry>()).next_multiple_of(1 << 16);
        // SAFETY: a fresh, zeroed allocation of ours.
        let entries = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<Entry>();
        if entries.is_null() {
            return None;
        }
        let Some(w) = m.wrap(entries.cast(), bytes) else {
            // Metal refused the wrap (the bridge logs where): this heap gets no twin.
            tracing::warn!(count, sampler, bytes, at = format_args!("{:#x}", entries as usize), "metal: a view heap's entries could not be wrapped: no Metal twin");
            // SAFETY: ours, unused.
            unsafe { VirtualFree(entries.cast(), 0, MEM_RELEASE) };
            return None;
        };
        let keys = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_wraps = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_nulls = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_levels = (0..count).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let chunks = (count as usize).div_ceil(1 << WRAP_CHUNK_SHIFT);
        let chunk_seen = (0..chunks).map(|_| [const { AtomicU64::new(0) }; 8]).collect();
        // Every entry a null one to begin with: the title's unwritten slots
        // and indices past them read as the console reads zeroed
        // descriptors (nothing, of any type), where an entry of zeros names
        // texture or sampler id 0, which faults the GPU.
        let null = unwritten(sampler);
        for i in 0..entries_count {
            // SAFETY: inside the entries.
            unsafe { entries.add(i).write(null) };
        }
        let mut heap = MetalHeap {
            sampler,
            count,
            entries,
            bytes,
            handle: w.handle,
            keys,
            slot_wraps,
            slot_nulls,
            slot_levels,
            chunk_seen,
            slot_locks: (0..SLOT_LOCKS).map(|_| Mutex::new(HashMap::new())).collect(),
            tex_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            scanned: AtomicU64::new(u64::MAX),
            forgotten: Mutex::new(Vec::new()),
            forgotten_epoch: AtomicU64::new(0),
            memory: None,
            strides: None,
            depth_slots: RwLock::new(HashMap::new()),
            depth_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            texback_slots: RwLock::new(HashMap::new()),
            texback_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            late_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        };
        if !sampler {
            // The null views shaders read where a slot holds no buffer view:
            // null raw views with a stand-in for typed accesses (a texture
            // buffer id 0 faults the GPU).
            let null = Entry { gpu: 0, view: stand_in(0).unwrap_or(0), metadata: 0 };
            for i in [victory_shader::emit::NULL_BUFFER_VIEW - 1, victory_shader::emit::NULL_BUFFER_VIEW] {
                if (i as usize) < entries_count {
                    // SAFETY: inside the entries.
                    unsafe { entries.add(i as usize).write(null) };
                }
            }
            // Pairs are raw buffer views: stride 4.
            heap.strides = Ours::new((entries_count * 4).next_multiple_of(1 << 16));
            if let Some(strides) = &heap.strides {
                for i in count as usize..(count as usize + pages::PAIR_ENTRIES as usize).min(entries_count) {
                    // SAFETY: inside the table, a dword per entry.
                    unsafe { strides.at.cast::<u32>().add(i).write(4) };
                }
            }
            let addresses = Ours::new((entries_count * 16).next_multiple_of(1 << 16));
            let marks = pages::unmarked(entries_count);
            heap.memory = pages::table(entries, count).zip(addresses).zip(marks).map(|((t, a), m)| (t, a, m));
            if heap.memory.is_none() {
                tracing::warn!(count, "metal: no page table for a view heap: its title memory reads read 0");
            }
        }
        let heap = Arc::new(heap);
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(Arc::as_ptr(&heap) as usize, Arc::downgrade(&heap));
        Some(heap)
    }

    /// A view heap's page table and view addresses (GPU addresses, the
    /// root SRVs `t0` and `t1` in the memory space).
    pub(crate) fn memory(&self) -> Option<(u64, u64)> {
        self.memory.as_ref().map(|(t, a, _)| (t.gpu(), a.gpu))
    }

    /// A view heap's view-stride table (GPU address, the root SRV `t255`).
    pub(crate) fn strides(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu)
    }

    /// A view heap's view marks (GPU address, the root SRV `VIEW_MARKS` in
    /// the memory space): none marks anything on Metal.
    pub(crate) fn marks(&self) -> Option<u64> {
        self.memory.as_ref().map(|(_, _, m)| m.gpu)
    }

    /// A view heap's index of wrap `id`'s raw SRV (its UAV is next), else
    /// of the null pair (`crate::metal::pages`).
    pub(crate) fn pair_index(&self, id: Option<u32>) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.pair_index(id))
    }

    /// Where a view heap's pairs start among its entries.
    pub(crate) fn pair_first(&self) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.first())
    }

    /// Snapshot the descriptor key together with the actual resource ID
    /// published to the converter. The striped lock is shared with writers;
    /// the pin and ID are verified again against the texture's view cache.
    pub(crate) fn framegen_slot(&self, index: u32) -> Option<(super::ViewPin, u64)> {
        if self.sampler || index >= self.count { return None; }
        let idx = index as usize;
        let (key, id) = {
            let _slot = self.slot_locks[(idx >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            let key = self.keys[idx].load(Ordering::Acquire);
            // SAFETY: idx is in bounds; write_entry publishes these three aligned atomic words.
            let words = unsafe { &*self.entries.add(idx).cast::<[AtomicU64; 3]>() };
            (key, words[1].load(Ordering::Acquire))
        };
        if key == 0 || key == FORGOTTEN_KEY { return None; }
        Some((view_at(key as u32, (key >> 32) as u32)?, id))
    }

    /// The Metal buffer of its entries, to bind at buffer 0 or 1.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    /// Entry `index` as it is now and its dword of the view-stride table, for a log line
    /// (`crate::shader_replace::logs_views`).
    pub(crate) fn peek(&self, index: usize) -> Option<(Entry, u32)> {
        if (index + 1) * size_of::<Entry>() > self.bytes {
            return None;
        }
        // SAFETY: inside the entries (checked); a racing mirror gives a torn entry at worst, for a log.
        let entry = unsafe { self.entries.add(index).read_volatile() };
        // SAFETY: the table holds a dword per entry.
        let stride = self.strides.as_ref().map_or(0, |s| unsafe { s.at.cast::<u32>().add(index).read_volatile() });
        Some((entry, stride))
    }

    /// Entry `index` as a test sets it, in place of a view of the title's.
    #[cfg(test)]
    pub(crate) fn set_for_test(&self, index: usize, entry: Entry) {
        assert!(index * size_of::<Entry>() < self.bytes);
        // SAFETY: inside the entries (checked); no GPU work reads them while a test writes.
        unsafe { write_entry(self.entries.add(index), entry) };
    }

    /// If slot `index` views a depth/stencil texture, returns `(texture, unordered)`.
    pub(crate) fn depth_at(&self, index: u32) -> Option<(Arc<crate::metal::texture::MetalTexture>, bool)> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.depth_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.depth_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).cloned()
    }

    /// If slot `index` holds an unordered view of a `crate::texback` texture, returns its title resource.
    pub(crate) fn texback_at(&self, index: u32) -> Option<This> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.texback_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.texback_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).map(|&r| r as This)
    }

    /// Makes every slot's entry again where its record changed: slot `i`'s
    /// record at `start + i * step`.
    pub(crate) fn scan(&self, start: u64, step: u64) {
        // Check region readability with `source_region` (one `VirtualQuery` per
        // committed region instead of a `ReadProcessMemory` syscall per 64 KiB page).
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        for i in 0..self.count {
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                self.mirror(i, at);
            }
        }
    }

    /// Re-mirrors any slots forgotten by [`forget_uses`] once new wraps have
    /// arrived since the last check.
    pub(crate) fn sync_forgotten(&self, start: u64, step: u64) {
        let epoch = crate::metal::memory::wrap_epoch();
        if self.forgotten_epoch.load(Ordering::Acquire) == epoch {
            return;
        }
        let mut slots = {
            let mut list = self.forgotten.lock().unwrap_or_else(|e| e.into_inner());
            if list.is_empty() {
                self.forgotten_epoch.store(epoch, Ordering::Release);
                return;
            }
            self.forgotten_epoch.store(epoch, Ordering::Release);
            std::mem::take(&mut *list)
        };
        slots.sort_unstable();
        slots.dedup();
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for i in slots {
            if i >= self.count {
                continue;
            }
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = crate::host::source_region(at as usize);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                match ranges.last_mut() {
                    Some((_, last)) if *last == i => *last = i + 1,
                    _ => ranges.push((i, i + 1)),
                }
            }
        }
        if !ranges.is_empty() {
            self.sync_ranges(&ranges, start, step);
        }
    }

    /// Whether frame `frame` has not had its whole scan yet (and takes it).
    pub(crate) fn scan_due(&self, frame: u64) -> bool {
        self.scanned.swap(frame, Ordering::Relaxed) != frame
    }

    /// Lock-free check whether slot `index` at `handle` differs from its mirrored key.
    #[inline]
    pub(crate) fn needs_mirror(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the caller passes a mapped descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let cur = self.keys[index as usize].load(Ordering::Acquire);
        !((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0))
    }

    /// Mirrors a batch of changed `(index, handle)` slots, sorting by slot index
    /// so adjacent slots in the same stripe share one stripe lock, one `VIEWS`
    /// read lock, one `WrapCacheGuard`, and one sharded `USES` update.
    pub(crate) fn sync_indices(&self, slots: &mut [(u32, u64)]) {
        if slots.is_empty() {
            return;
        }
        if slots.len() > 1 {
            slots.sort_unstable_by_key(|&(idx, _)| idx);
            let mut w = 1usize;
            for r in 1..slots.len() {
                if slots[r].0 != slots[w - 1].0 {
                    slots[w] = slots[r];
                    w += 1;
                }
            }
            self.sync_changed(&slots[..w]);
            return;
        }
        self.sync_changed(slots);
    }

    /// Mirrors changed slots across mapped slot ranges `ranges` (each `[first, last)`
    /// in ascending order), fast-skipping unchanged/clean-null slots inline and
    /// hoisting `BUILDING.read()`, `WrapCacheGuard`, per-stripe locks, `VIEWS.read()`,
    /// and sharded `USES` updates across all ranges.
    pub(crate) fn sync_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) {
        let mut changed = Vec::new();
        for &(first, last) in ranges {
            let end = last.min(self.count);
            for idx in first..end {
                let handle = start + u64::from(idx) * step;
                // SAFETY: caller verified the region containing `handle` is mapped.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                let cur = self.keys[idx as usize].load(Ordering::Acquire);
                if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                    continue;
                }
                changed.push((idx, handle));
            }
        }
        if changed.is_empty() {
            return;
        }
        self.sync_changed(&changed);
    }

    fn sync_changed(&self, changed: &[(u32, u64)]) {
        let cache = view_cache_on();
        let frame = if cache { crate::frame::current() } else { 0 };
        if changed.len() == 1 {
            let (idx, handle) = changed[0];
            let mut drop_item = None;
            let mut cache_insert = Vec::new();
            let mut forgot_before = 0;
            {
                let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
                let sid = (idx as usize >> 8) & (SLOT_LOCKS - 1);
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the caller verified the page containing `handle` is mapped.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                let cur = self.keys[idx as usize].load(Ordering::Acquire);
                let noted = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                    None
                } else if tag != VIEW_TAG || key == 0 {
                    drop_item = self.clear_in_stripe(&mut stripe, idx);
                    None
                } else if let Some(hit) = self.cached_view(cache, i, generation, frame) {
                    drop_item = self.write_cached_in_stripe(&mut stripe, idx, key, hit);
                    None
                } else {
                    forgot_before = super::views_forgot();
                    let view = view_at(i, generation);
                    let (d, n, cached) = self.write_view_in_stripe(&mut stripe, idx, key, generation, view, cache);
                    drop_item = d;
                    cache_insert.extend(cached.map(|c| (i, generation, c)));
                    n
                };
                drop(stripe);
                keep_cached(&mut cache_insert, forgot_before);
                if let Some((wrap_id, chunk)) = noted {
                    self.note_use_chunk(wrap_id, chunk);
                }
            }
            drop(drop_item);
            return;
        }
        let mut drops = Vec::new();
        {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
            let mut noted: Vec<(u64, u32)> = Vec::new();
            let mut stripe_live: Vec<(u32, u64)> = Vec::new();
            let mut batch_keys: Vec<(u32, u32)> = Vec::new();
            let mut cache_inserts: Vec<(u32, u32, CachedMetalView)> = Vec::new();
            let mut pos = 0usize;
            while pos < changed.len() {
                let sid = (changed[pos].0 as usize >> 8) & (SLOT_LOCKS - 1);
                let mut end_pos = pos + 1;
                while end_pos < changed.len() && ((changed[end_pos].0 as usize >> 8) & (SLOT_LOCKS - 1)) == sid {
                    end_pos += 1;
                }
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                stripe_live.clear();
                batch_keys.clear();
                for &(idx, handle) in &changed[pos..end_pos] {
                    // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
                    // SAFETY: the caller verified the page containing `handle` is mapped.
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    let cur = self.keys[idx as usize].load(Ordering::Acquire);
                    if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                        continue;
                    }
                    if tag != VIEW_TAG || key == 0 {
                        if let Some(d) = self.clear_in_stripe(&mut stripe, idx) {
                            drops.push(d);
                        }
                    } else if let Some(hit) = self.cached_view(cache, i, generation, frame) {
                        if let Some(d) = self.write_cached_in_stripe(&mut stripe, idx, key, hit) {
                            drops.push(d);
                        }
                    } else {
                        stripe_live.push((idx, key));
                        batch_keys.push((i, generation));
                    }
                }
                if !batch_keys.is_empty() {
                    let forgot_before = super::views_forgot();
                    let pins = super::views_at_batch(&batch_keys);
                    for (((idx, key), (i, generation)), pin) in stripe_live.iter().copied().zip(batch_keys.iter().copied()).zip(pins) {
                        let (drop_item, use_item, cached) = self.write_view_in_stripe(&mut stripe, idx, key, generation, pin, cache);
                        if let Some(d) = drop_item {
                            drops.push(d);
                        }
                        if let Some(u) = use_item {
                            noted.push(u);
                        }
                        cache_inserts.extend(cached.map(|c| (i, generation, c)));
                    }
                    drop(stripe);
                    keep_cached(&mut cache_inserts, forgot_before);
                }
                pos = end_pos;
            }
            if !noted.is_empty() {
                self.note_uses_batch(&mut noted);
            }
        }
        drop(drops);
    }

    #[inline]
    fn chunk_has_wrap(&self, chunk: u32, wrap_id: u64) -> bool {
        for s in &self.chunk_seen[chunk as usize] {
            if s.load(Ordering::Acquire) == wrap_id {
                return true;
            }
        }
        false
    }

    #[inline]
    fn chunk_mark_wrap(&self, chunk: u32, wrap_id: u64) {
        let row = &self.chunk_seen[chunk as usize];
        for s in row {
            let cur = s.load(Ordering::Relaxed);
            if cur == wrap_id {
                return;
            }
            if cur == 0 && s.compare_exchange(0, wrap_id, Ordering::Release, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        let slot = ((wrap_id ^ (wrap_id >> 17)) as usize) & 7;
        row[slot].store(wrap_id, Ordering::Release);
    }

    /// Clears slot `index` to unwritten while holding `BUILDING.read()` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn clear_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
    ) -> Option<(
        Option<super::ViewPin>,
        Option<Arc<crate::metal::texture::MetalTexture>>,
        Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    )> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::note_slot_level(old, self.slot_levels[idx_u].load(Ordering::Relaxed), false);
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        self.slot_nulls[idx_u].store(0, Ordering::Relaxed);
        // VICTORY_METAL_VIEW_HOLD_ORDER keeps entries held longer: a cleared slot drops its own.
        if HELD_N.load(Ordering::Acquire) != 0 && crate::metal::texture::hold_order_mode() == 1 {
            let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = held.as_mut() {
                m.remove(&(self as *const MetalHeap as usize, index));
                HELD_N.store(m.len(), Ordering::Release);
            }
        }
        self.set(index, unwritten(self.sampler), false, old_tex.as_ref());
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write([0; 4]) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write_volatile(0) };
        }
        self.keys[idx_u].store(0, Ordering::Release);
        (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth))
    }

    /// Writes resolved `view` for `key` into slot `index` while holding
    /// `BUILDING.read()` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn write_view_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        generation: u32,
        view: Option<super::ViewPin>,
        cache: bool,
    ) -> (
        Option<(
            Option<super::ViewPin>,
            Option<Arc<crate::metal::texture::MetalTexture>>,
            Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
        )>,
        Option<(u64, u32)>,
        Option<CachedMetalView>,
    ) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        let mut meta = SlotMeta::default();
        let epoch_before = crate::metal::memory::wrap_epoch();
        // The slot stops showing its texture before the new entry is made, so
        // that a texture this slot alone showed from a finer level can be
        // made smaller for it (`VICTORY_METAL_TEX_VIEW_LEVELS`).
        if had_tex && let Some(old) = stripe.get(&index) {
            crate::metal::texture::note_slot_level(old, self.slot_levels[idx_u].load(Ordering::Relaxed), false);
        }
        // `VICTORY_MIPS_ON_CARD`: a view of a mip handle is
        // noted before its entry is made, under the stripe's lock: an
        // exchange of the handle's texture that runs meanwhile finds the
        // slot and writes it again when this is done ([`remake_mip`]).
        if let Some(View::Placed(_, resource, desc)) = view.as_deref()
            && resource[0] != 1
            && crate::mips::is_handle(u64::from(desc[10]) | u64::from(desc[11]) << 32)
        {
            let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::metal::mipcard::slot_made(handle, self as *const MetalHeap as usize, index, key, resource, desc);
        }
        let entry = match view.as_deref() {
            Some(v) => entry(v, self.sampler, &mut meta),
            None => unwritten(self.sampler),
        };
        let revisit = meta.revisit;
        let new_tex = meta.texture;
        let hold_tex = if view_hold_mode() != 0 { new_tex.clone() } else { None };
        let new_depth = meta.depth;
        let new_texback = meta.texback;
        let wrap_id = meta.wrap_id;
        let null_view = meta.null_view;
        let words = if self.memory.is_some() {
            super::host::address_words(view.as_deref(), crate::shader_cache::descriptor_as_data())
        } else {
            [0; 4]
        };
        let stride_val = if self.strides.is_some() {
            view.as_deref().map_or(0, |v| super::host::view_stride(v) | super::host::view_kind(v))
        } else {
            0
        };
        let has_view = view.is_some();
        let cached = (cache
            && has_view
            && self.cacheable(generation)
            && wrap_id == 0
            && meta.missed_va == 0
            && new_texback.is_none()
            && !revisit
            && (meta.cache_owner.is_some() || meta.cache_sampler))
            .then(|| CachedMetalView {
                generation,
                sampler: self.sampler,
                entry,
                words,
                stride_val,
                null_view,
                level: meta.level,
                owner: meta.cache_owner.as_ref().map(Arc::downgrade),
                texture: new_tex.as_ref().map(Arc::downgrade),
                depth: new_depth.as_ref().map(|(t, unordered)| (Arc::downgrade(t), *unordered)),
            });
        if cache && has_view && self.cacheable(generation) {
            VIEW_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
        }
        let defer_view = view.as_ref().is_some_and(|v| v.has_held());
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id, Ordering::Relaxed);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        if let Some(new) = new_tex.as_ref() {
            crate::metal::texture::note_slot_level(new, meta.level, true);
            self.slot_levels[idx_u].store(meta.level, Ordering::Relaxed);
        }
        let mut late = false;
        if new_tex.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, new_tex.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match new_tex {
                    Some(t) => {
                        late = crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            } else if late_entries() && let Some(t) = &new_tex {
                late = crate::metal::texture::queue_upload(t);
            }
        }
        if let Some(dt) = new_depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if let Some(tb) = new_texback {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, tb);
            self.texback_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let me = self as *const MetalHeap as usize;
        if !hold_entry(me, self.handle, self.entries, index, entry, hold_tex.as_ref()) {
            self.set(index, entry, late, old_tex.as_ref());
        }
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write_volatile(stride_val) };
        }
        if meta.missed_va != 0 {
            let heap_addr = self as *const MetalHeap as usize;
            let page = meta.missed_va >> 16;
            let retry_now = {
                note_missed_slot(page, heap_addr, index);
                crate::metal::memory::wrap_epoch() != epoch_before
                    && crate::metal::memory::translate(meta.missed_va, 1).is_some()
            };
            if retry_now {
                self.keys[idx_u].store(FORGOTTEN_KEY, Ordering::Release);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else {
                self.keys[idx_u].store(if has_view { key } else { 0 }, Ordering::Release);
            }
        } else {
            self.keys[idx_u].store(if has_view { key } else { 0 }, Ordering::Release);
        }
        if revisit {
            // As a slot whose wrap was missed: mirrored again at the next sync.
            self.keys[idx_u].store(FORGOTTEN_KEY, Ordering::Release);
            self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
            self.forgotten_epoch.store(u64::MAX, Ordering::Release);
        }
        let drop_item = (defer_view || old_tex.is_some() || old_depth.is_some()).then_some((
            if defer_view { view } else { None },
            old_tex,
            old_depth,
        ));
        (drop_item, wrap_noted, cached)
    }

    /// Whether entries of views of record generation `generation` are kept:
    /// table views, and with `VICTORY_METAL_PLACED_CACHE` placed views in a
    /// view heap.
    fn cacheable(&self, generation: u32) -> bool {
        match super::inline::kind(generation) {
            0 => true,
            super::inline::PLACED => !self.sampler && placed_cache_on(),
            _ => false,
        }
    }

    /// The kept entry of view `(i, generation)` for this heap, if kept and live.
    fn cached_view(&self, cache: bool, i: u32, generation: u32, frame: u64) -> Option<ResolvedCachedView> {
        if !cache || !self.cacheable(generation) {
            return None;
        }
        let hit = if super::inline::kind(generation) == 0 {
            lookup_view_cache(i, generation, self.sampler, frame)?
        } else {
            lookup_placed_cache(u64::from(generation) << 32 | u64::from(i), frame)?
        };
        VIEW_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        Some(hit)
    }

    /// Writes kept entry `hit` for `key` into slot `index` while holding
    /// `BUILDING.read()` and its stripe lock: [`write_view_in_stripe`] for a
    /// view of no wrap, with the entry already made.
    #[allow(clippy::type_complexity)]
    fn write_cached_in_stripe(
        &self,
        stripe: &mut HashMap<u32, Arc<crate::metal::texture::MetalTexture>>,
        index: u32,
        key: u64,
        hit: ResolvedCachedView,
    ) -> Option<(
        Option<super::ViewPin>,
        Option<Arc<crate::metal::texture::MetalTexture>>,
        Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    )> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        if had_tex && let Some(old) = stripe.get(&index) {
            crate::metal::texture::note_slot_level(old, self.slot_levels[idx_u].load(Ordering::Relaxed), false);
        }
        self.slot_nulls[idx_u].store(hit.null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        if let Some(new) = hit.texture.as_ref() {
            crate::metal::texture::note_slot_level(new, hit.level, true);
            self.slot_levels[idx_u].store(hit.level, Ordering::Relaxed);
        }
        let hold_tex = if view_hold_mode() != 0 { hit.texture.clone() } else { None };
        let mut late = false;
        if hit.texture.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, hit.texture.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match hit.texture {
                    Some(t) => {
                        late = crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            } else if late_entries() && let Some(t) = &hit.texture {
                late = crate::metal::texture::queue_upload(t);
            }
        }
        if let Some(dt) = hit.depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        let me = self as *const MetalHeap as usize;
        if !hold_entry(me, self.handle, self.entries, index, hit.entry, hold_tex.as_ref()) {
            self.set(index, hit.entry, late, old_tex.as_ref());
        }
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(hit.words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write_volatile(hit.stride_val) };
        }
        self.keys[idx_u].store(key, Ordering::Release);
        (old_tex.is_some() || old_depth.is_some()).then_some((None, old_tex, old_depth))
    }

    /// Writes slot `index`'s entry, or with `VICTORY_METAL_LATE_ENTRIES` has
    /// the GPU write it after what was submitted before ([`take_late`]) when
    /// it views a copy waiting for an upload (`late`) or the slot has such an
    /// entry still to write: work already submitted keeps reading the old
    /// one, and `old`, the texture it views, until then.
    fn set(&self, index: u32, entry: Entry, late: bool, old: Option<&Arc<crate::metal::texture::MetalTexture>>) {
        let i = index as usize;
        let bit = 1u64 << (i & 63);
        if !late && self.late_bits[i >> 6].load(Ordering::Acquire) & bit == 0 {
            // SAFETY: inside our entries.
            unsafe { write_entry(self.entries.add(i), entry) };
            return;
        }
        let me = self as *const MetalHeap as usize;
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        *slots.get_or_insert_with(HashMap::new).entry((me, index)).or_default() += 1;
        self.late_bits[i >> 6].fetch_or(bit, Ordering::Release);
        LATE.lock().unwrap_or_else(|e| e.into_inner()).push((me, index, entry, old.cloned()));
        LATE_WRITES.fetch_add(1, Ordering::Relaxed);
    }

    /// `VICTORY_MIPS_ON_CARD`, [`remake_mip`]: slot `index`,
    /// if it is still made from record `key`, takes the entry of `view` (a
    /// view of a mip handle whose texture changed) late: written by the GPU
    /// after the uploads recorded before the next [`take_late`]. The slot
    /// holds the new texture from here; the old one is held by the late
    /// entry until the GPU has run it. False: the slot was written since.
    fn remake(&self, index: u32, key: u64, view: &View) -> bool {
        if index >= self.count {
            return false;
        }
        let i = index as usize;
        let bit = 1u64 << (i & 63);
        let old = {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let mut stripe = self.slot_locks[(i >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            if self.keys[i].load(Ordering::Acquire) != key {
                return false;
            }
            let had_tex = self.tex_bits[i >> 6].load(Ordering::Relaxed) & bit != 0;
            if had_tex && let Some(old) = stripe.get(&index) {
                crate::metal::texture::note_slot_level(old, self.slot_levels[i].load(Ordering::Relaxed), false);
            }
            let mut meta = SlotMeta::default();
            let entry = entry(view, self.sampler, &mut meta);
            let old = match meta.texture {
                Some(t) => {
                    crate::metal::texture::note_slot_level(&t, meta.level, true);
                    self.slot_levels[i].store(meta.level, Ordering::Relaxed);
                    self.tex_bits[i >> 6].fetch_or(bit, Ordering::Release);
                    stripe.insert(index, t)
                }
                None => {
                    self.tex_bits[i >> 6].fetch_and(!bit, Ordering::Release);
                    stripe.remove(&index)
                }
            };
            self.set(index, entry, true, old.as_ref());
            old
        };
        drop(old);
        true
    }

    /// Makes slot `index`'s entry from the title's record at `handle`.
    pub(crate) fn mirror(&self, index: u32, handle: u64) {
        if index >= self.count {
            return;
        }
        // SAFETY: the caller passes a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let slot = &self.keys[index as usize];
        let cur = slot.load(Ordering::Acquire);
        if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
            return;
        }
        let cache = view_cache_on();
        let frame = if cache { crate::frame::current() } else { 0 };
        let drop_item = {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let mut stripe = self.slot_locks[(index as usize >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
            // SAFETY: the caller passes a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            let cur = slot.load(Ordering::Acquire);
            let (drop_item, noted) = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                (None, None)
            } else if tag != VIEW_TAG || key == 0 {
                (self.clear_in_stripe(&mut stripe, index), None)
            } else if let Some(hit) = self.cached_view(cache, i, generation, frame) {
                (self.write_cached_in_stripe(&mut stripe, index, key, hit), None)
            } else {
                let forgot_before = super::views_forgot();
                let view = view_at(i, generation);
                let (d, n, cached) = self.write_view_in_stripe(&mut stripe, index, key, generation, view, cache);
                let mut insert: Vec<(u32, u32, CachedMetalView)> = cached.map(|c| (i, generation, c)).into_iter().collect();
                drop(stripe);
                keep_cached(&mut insert, forgot_before);
                if let Some((wrap, chunk)) = n {
                    self.note_use_chunk(wrap, chunk);
                }
                return drop(d);
            };
            drop(stripe);
            if let Some((wrap, chunk)) = noted {
                self.note_use_chunk(wrap, chunk);
            }
            drop_item
        };
        drop(drop_item);
    }

    /// Records that chunk `chunk` of this heap references wrap `wrap_id`, then
    /// publishes `wrap_id` in `chunk_seen[chunk]` so subsequent slots in this
    /// chunk referencing the same wrap skip `USES` completely.
    fn note_use_chunk(&self, wrap_id: u64, chunk: u32) {
        let me = self as *const MetalHeap as usize;
        {
            let mut uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
            uses.get_or_insert_with(HashMap::new).entry(wrap_id).or_default().insert((me, chunk));
        }
        self.chunk_mark_wrap(chunk, wrap_id);
    }

    /// Records a batch of `(wrap_id, chunk)` uses grouped by shard so each
    /// shard lock is acquired at most once per batch.
    fn note_uses_batch(&self, items: &mut [(u64, u32)]) {
        let me = self as *const MetalHeap as usize;
        if items.len() == 1 {
            let (wrap_id, chunk) = items[0];
            self.note_use_chunk(wrap_id, chunk);
            return;
        }
        items.sort_unstable_by_key(|&(wrap_id, chunk)| ((wrap_id as usize) & (USE_SHARDS - 1), wrap_id, chunk));
        let mut i = 0;
        while i < items.len() {
            let shard = (items[i].0 as usize) & (USE_SHARDS - 1);
            let mut j = i + 1;
            while j < items.len() && ((items[j].0 as usize) & (USE_SHARDS - 1)) == shard {
                j += 1;
            }
            {
                let mut uses = USES[shard].lock().unwrap_or_else(|e| e.into_inner());
                let map = uses.get_or_insert_with(HashMap::new);
                let mut prev = (0u64, u32::MAX);
                for &(wrap_id, chunk) in &items[i..j] {
                    if (wrap_id, chunk) == prev {
                        continue;
                    }
                    prev = (wrap_id, chunk);
                    map.entry(wrap_id).or_default().insert((me, chunk));
                }
            }
            let mut prev = (0u64, u32::MAX);
            for &(wrap_id, chunk) in &items[i..j] {
                if (wrap_id, chunk) == prev {
                    continue;
                }
                prev = (wrap_id, chunk);
                self.chunk_mark_wrap(chunk, wrap_id);
            }
            i = j;
        }
    }
}

/// A view heap twin of our own with no title slots, for draws and
/// dispatches that bind none (title memory through its page table only).
pub(crate) fn own() -> Option<&'static MetalHeap> {
    static OWN: std::sync::OnceLock<Option<Arc<MetalHeap>>> = std::sync::OnceLock::new();
    OWN.get_or_init(|| MetalHeap::new(false, 0)).as_deref()
}

/// Live heap twins by pinned `Arc::as_ptr` address (`Weak` so upgrading is
/// memory-safe and a moved stack value can never be registered).
static LIVE: Mutex<Option<HashMap<usize, Weak<MetalHeap>>>> = Mutex::new(None);
/// Sharded by wrap instance id: the `(twin, chunk)` 1,024-slot chunks that
/// contain slots made from that wrap (`forget_uses` scans each chunk's
/// `slot_wraps` under `BUILDING.write()`).
const USE_SHARDS: usize = 64;
type UseMap = HashMap<u64, std::collections::HashSet<(usize, u32)>>;
static USES: [Mutex<Option<UseMap>>; USE_SHARDS] = [const { Mutex::new(None) }; USE_SHARDS];

#[inline]
fn use_shard(wrap_id: u64) -> &'static Mutex<Option<UseMap>> {
    &USES[(wrap_id as usize) & (USE_SHARDS - 1)]
}

/// Slots forgotten because the wrap they named went.
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Slots made null because their wrap went, so far.
#[cfg(test)]
pub(crate) fn forgotten() -> u64 {
    FORGOTTEN.load(Ordering::Relaxed)
}

/// Wrap instance `wrap_id` is gone: every slot still made from it is null
/// until made again (a typed view's texture buffer and the wrap's GPU
/// addresses are gone).
fn forget_uses(wrap_id: u64) {
    let Some(list) = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|u| u.remove(&wrap_id)) else {
        return;
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let default_stand = stand_in(0).unwrap_or(0);
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        let mut added = Vec::new();
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id {
                h.slot_wraps[slot].store(0, Ordering::Relaxed);
                h.keys[slot].store(FORGOTTEN_KEY, Ordering::Release);
                let null_view = h.slot_nulls[slot].load(Ordering::Relaxed);
                let view = if null_view != 0 { null_view } else { default_stand };
                h.set(slot as u32, Entry { view, ..Entry::default() }, false, None);
                added.push(slot as u32);
            }
        }
        if !added.is_empty() {
            FORGOTTEN.fetch_add(added.len() as u64, Ordering::Relaxed);
            h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&added);
        }
    }
}

/// Slots whose buffer lookup missed a wrap, keyed by 64 KiB page (`va >> 16`),
/// so only newly arriving wraps covering that exact page re-queue those slots.
static MISSED_WAITS: Mutex<Option<HashMap<u64, Vec<(usize, u32)>>>> = Mutex::new(None);
static MISSED_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_missed_slot(page: u64, heap: usize, slot: u32) {
    let mut map = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let list = map.get_or_insert_with(HashMap::new).entry(page).or_default();
    if !list.contains(&(heap, slot)) {
        list.push((heap, slot));
        MISSED_WAITS_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Wakes any descriptor slots waiting on pages inside `[at .. at + len)`.
pub(crate) fn wraps_arrived(at: u64, len: u64) {
    if len == 0 || MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let first_page = at >> 16;
    let last_page = at.saturating_add(len - 1) >> 16;
    let woken: Vec<(usize, u32)> = {
        let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let pages: Vec<u64> = if (last_page - first_page) < map.len() as u64 {
            (first_page..=last_page).filter(|p| map.contains_key(p)).collect()
        } else {
            map.keys().copied().filter(|&p| p >= first_page && p <= last_page).collect()
        };
        if pages.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for p in pages {
            if let Some(list) = map.remove(&p) {
                MISSED_WAITS_COUNT.fetch_sub(list.len(), Ordering::Release);
                out.extend(list);
            }
        }
        out
    };
    if woken.is_empty() {
        return;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let mut by_heap: HashMap<usize, Vec<u32>> = HashMap::new();
    for (heap, slot) in woken {
        by_heap.entry(heap).or_default().push(slot);
    }
    for (heap, slots) in by_heap {
        let Some(h) = heaps.get(&heap) else { continue };
        for &slot in &slots {
            if (slot as usize) < h.keys.len() {
                h.keys[slot as usize].store(FORGOTTEN_KEY, Ordering::Release);
            }
        }
        h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots);
        h.forgotten_epoch.store(u64::MAX, Ordering::Release);
    }
}

fn forget_missed_heap(heap: usize) {
    if MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let mut removed = 0usize;
    map.retain(|_, list| {
        let before = list.len();
        list.retain(|&(h, _)| h != heap);
        removed += before - list.len();
        !list.is_empty()
    });
    if removed > 0 {
        MISSED_WAITS_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

/// `VICTORY_METAL_LATE_ENTRIES=1`: a slot that
/// newly views a copy waiting for its upload, or one bound again whose
/// memory may have changed since it was uploaded (uploaded again before the
/// next submission, `crate::metal::texture::queue_upload`), takes its entry
/// on the GPU, recorded after that upload ([`take_late`]); until then work
/// already submitted reads the slot's old entry. The `Submit` worker also
/// waits up to 1 ms for the batch that follows an upload, to commit them
/// together.
pub(crate) fn late_entries() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_LATE_ENTRIES");
        if on {
            tracing::info!("VICTORY_METAL_LATE_ENTRIES=1: entries of slots that wait for an upload are written by the GPU after it");
        }
        on
    })
}

type LateEntry = (usize, u32, Entry, Option<Arc<crate::metal::texture::MetalTexture>>);

/// Entries for the GPU to write ([`MetalHeap::set`]): heap, slot, entry,
/// and the texture the slot viewed.
static LATE: Mutex<Vec<LateEntry>> = Mutex::new(Vec::new());
/// Per (heap, slot): entries the GPU has yet to write.
static LATE_SLOTS: Mutex<Option<HashMap<(usize, u32), u32>>> = Mutex::new(None);
/// Entries made late, since the last [`take_late_writes`].
static LATE_WRITES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_late_writes() -> u64 {
    LATE_WRITES.swap(0, Ordering::Relaxed)
}

/// Whether entries wait to be recorded for the GPU ([`take_late`]).
pub(crate) fn has_late() -> bool {
    late_entries() && !LATE.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// `VICTORY_MIPS_ON_CARD`: slot `index` of the heap at `heap`,
/// made from record `key` as the view `(resource, desc)` of a mip handle,
/// is written again for the texture the handle shows now, late
/// ([`MetalHeap::remake`]). False: the heap is gone or the slot was written
/// since, and the handle forgets it.
pub(crate) fn remake_mip(heap: usize, index: u32, key: u64, resource: &[u32; 14], desc: &[u32; 16]) -> bool {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|l| l.get(&heap)?.upgrade());
    live.is_some_and(|h| h.remake(index, key, &View::Placed(false, *resource, *desc)))
}

/// Entries a submission writes: their slots take entries at once again
/// when it is dropped, once the GPU ran it.
pub(crate) struct Published(Vec<(Arc<MetalHeap>, u32, Option<Arc<crate::metal::texture::MetalTexture>>)>);

impl Drop for Published {
    fn drop(&mut self) {
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for (h, index, _) in &self.0 {
            written(&mut slots, Arc::as_ptr(h) as usize, *index, Some(h));
        }
    }
}

/// One of slot `index`'s late entries was written (or its heap `h` went).
fn written(slots: &mut Option<HashMap<(usize, u32), u32>>, heap: usize, index: u32, h: Option<&MetalHeap>) {
    let Some(map) = slots.as_mut() else { return };
    let Some(n) = map.get_mut(&(heap, index)) else { return };
    *n -= 1;
    if *n == 0 {
        map.remove(&(heap, index));
        if let Some(h) = h {
            let i = index as usize;
            h.late_bits[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::Release);
        }
    }
}

/// Heap `heap` went: its entries are not written, nor into a heap made at
/// its address.
fn forget_late(heap: usize) {
    let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<LateEntry> = LATE.lock().unwrap_or_else(|e| e.into_inner()).extract_if(.., |e| e.0 == heap).collect();
    for &(h, index, ..) in &gone {
        written(&mut slots, h, index, None);
    }
}

/// Records into `stream`, after the uploads it holds, the GPU's writes of
/// the late entries: each slot's last. The staging memory to keep until the
/// GPU ran it.
pub(crate) fn take_late(stream: &mut crate::metal::Stream) -> Option<crate::metal::texture::Staging> {
    let (late, heaps) = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let late = std::mem::take(&mut *LATE.lock().unwrap_or_else(|e| e.into_inner()));
        let heaps: HashMap<usize, Arc<MetalHeap>> =
            late.iter().filter_map(|&(h, ..)| Some((h, live.as_ref()?.get(&h)?.upgrade()?))).collect();
        (late, heaps)
    };
    if late.is_empty() {
        return None;
    }
    let mut last = std::collections::BTreeMap::new();
    let mut kept = Vec::with_capacity(late.len());
    {
        let mut slots = LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for (heap, index, entry, old) in late {
            match heaps.get(&heap) {
                Some(h) => {
                    last.insert((heap, index), entry);
                    kept.push((h.clone(), index, old));
                }
                None => written(&mut slots, heap, index, None),
            }
        }
    }
    let published = Published(kept);
    if last.is_empty() {
        return None;
    }
    let size = size_of::<Entry>();
    let Some((buffer, at, mut staging)) = crate::metal::texture::stage(last.len() * size) else {
        for (&(heap, index), &entry) in &last {
            // SAFETY: inside a live heap's entries.
            unsafe { write_entry(heaps[&heap].entries.add(index as usize), entry) };
        }
        return None;
    };
    let mut runs: Vec<(usize, u32, usize, u32)> = Vec::new();
    for (k, (&(heap, index), &entry)) in last.iter().enumerate() {
        // SAFETY: inside the staging memory, page-aligned.
        unsafe { at.cast::<Entry>().add(k).write(entry) };
        match runs.last_mut() {
            Some((h, first, _, n)) if *h == heap && *first + *n == index => *n += 1,
            _ => runs.push((heap, index, k, 1)),
        }
    }
    for (heap, first, k, n) in runs {
        let to = u64::from(first) * size as u64;
        stream.copy((buffer, (k * size) as u64), (heaps[&heap].handle, to), u64::from(n) * size as u64);
    }
    staging.keep(published);
    Some(staging)
}

impl Drop for MetalHeap {
    fn drop(&mut self) {
        let self_addr = self as *const MetalHeap as usize;
        forget_missed_heap(self_addr);
        forget_late(self_addr);
        for stripe in self.slot_locks.iter() {
            let textures = std::mem::take(&mut *stripe.lock().unwrap_or_else(|e| e.into_inner()));
            for (index, t) in textures {
                crate::metal::texture::note_slot_level(&t, self.slot_levels[index as usize].load(Ordering::Relaxed), false);
                crate::metal::texture::remove_slot(&t);
            }
        }
        if let Some(live) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            live.remove(&self_addr);
        }
        forget_held(self as *const MetalHeap as usize);
        // The page table writes pairs into the entries: no longer.
        if let Some((table, _, _)) = &self.memory {
            pages::forget(table);
        }
        // Lists recorded or running may still read it: released and freed
        // frames on (`metal::memory::bury`).
        crate::metal::memory::bury(self.handle);
        crate::metal::memory::bury_memory(self.entries.cast());
        let _ = self.bytes;
    }
}

/// A buffer view's range from its description words: (offset, size) in
/// bytes, given the buffer's size. SRV and UAV descriptions differ in where
/// the buffer fields are.
pub(crate) fn buffer_range(desc: &[u32; 10], unordered: bool, len: u64) -> (u64, u64) {
    let (format, dimension) = (desc[0], desc[1]);
    const BUFFER: u32 = 1;
    const RAW: u32 = 1;
    if dimension != BUFFER {
        return (0, len);
    }
    // SRV: union at word 4; UAV: at word 2 (no component mapping).
    let at = if unordered { 2 } else { 4 };
    let first = u64::from(desc[at]) | u64::from(desc[at + 1]) << 32;
    let (elements, stride) = (u64::from(desc[at + 2]), u64::from(desc[at + 3]));
    // The flags are word 8 in both.
    let flags = desc[8];
    let size = if flags & RAW != 0 {
        4
    } else if stride != 0 {
        stride
    } else {
        crate::resource::element(format).map_or(4, |(bytes, _)| bytes)
    };
    let offset = first.saturating_mul(size).min(len);
    (offset, (elements * size).min(len - offset))
}

fn entry(view: &View, sampler: bool, meta: &mut SlotMeta) -> Entry {
    match view {
        View::Constant(address, size) => {
            pages::name_holding(*address, u64::from(*size));
            buffer(*address, u64::from(*size), meta)
        }
        View::Shader(resource, desc) | View::Unordered(resource, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            // A ray-tracing structure's view (`VICTORY_STRUCTURE_VIEWS=1`):
            // shaders walk it by address.
            if crate::mac_switches::structure_views()
                && let Some(location) = super::host::structure_location(view)
            {
                pages::name_holding(location, 1);
            }
            if *resource == 0 {
                meta.cache_sampler = true;
                return null_view(desc.as_ref(), unordered);
            }
            match crate::resource::buffer_bytes(*resource as This) {
                Some((at, len)) => buffer_view(at as u64, len, desc.as_ref(), unordered, meta),
                None => match texture_entry(*resource as This, desc.as_ref(), unordered, meta) {
                    Some(e) => e,
                    None => {
                        meta.depth = None;
                        meta.texback = None;
                        meta.cache_owner = None;
                        null_view(desc.as_ref(), unordered)
                    }
                },
            }
        }
        // Views of memory the title placed itself, as the D3D12 path makes
        // them: a texture's as a view of the title texture made at that
        // memory, a buffer's as a view of the memory's range.
        View::Placed(unordered, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if resource[0] == 1 {
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                buffer_view(address, len, words.as_ref(), *unordered, meta)
            } else if address == 0 {
                meta.cache_sampler = true;
                null_view(desc[..10].try_into().ok(), *unordered)
            } else if crate::mips::is_handle(address) {
                // `VICTORY_MIPS_ON_CARD`: a view of a mip
                // handle is a view of the texture the handle shows now
                // (`crate::metal::mipcard`), the view's levels the title's
                // ([`MetalTexture::view`] takes the texture's first level
                // off); null while it shows none, and written again when
                // its texture changes ([`remake_mip`]).
                meta.mip = address;
                let words: Option<&[u32; 10]> = desc[..10].try_into().ok();
                let made = crate::metal::mipcard::shown(address).and_then(|t| {
                    let held = t.drop;
                    let mut e = texture_entry_of(t, std::ptr::null(), words, *unordered, meta)?;
                    // Diagnostics (`VICTORY_MIPS_VIEW_FLOOR=<n>`, unset: 0): the view shows no level
                    // finer than `n`, by its LOD clamp, to tell what a finer level adds to the picture
                    // from a fault (the levels are on the card all the same).
                    let floor = crate::metal::mipcard::view_floor();
                    let starts = crate::metal::mipcard::first_mip(&desc[..10]).max(held);
                    if floor > starts && e.metadata == 0 {
                        e.metadata = u64::from(((floor - starts) as f32).to_bits());
                    }
                    Some(e)
                });
                meta.cache_owner = None;
                match made {
                    Some(e) => e,
                    None => {
                        meta.texture = None;
                        meta.depth = None;
                        null_view(words, *unordered)
                    }
                }
            } else {
                match super::host::placed_texture(view) {
                    Some(v) => entry(&v, sampler, meta),
                    None => {
                        note_placed_miss(resource, desc);
                        null_view(desc[..10].try_into().ok(), *unordered)
                    }
                }
            }
        }
        View::Sampler(words) if sampler => {
            meta.cache_sampler = true;
            sampler_entry(*words)
        }
        View::ConsoleSampler(words) if sampler => {
            meta.cache_sampler = true;
            let d = crate::sampler::console(words, true);
            let b = d.BorderColor;
            sampler_entry([
                d.Filter.0 as u32,
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
                d.MipLODBias.to_bits(),
                d.MaxAnisotropy,
                d.ComparisonFunc.0 as u32,
                b[0].to_bits(),
                b[1].to_bits(),
                b[2].to_bits(),
                b[3].to_bits(),
                d.MinLOD.to_bits(),
                d.MaxLOD.to_bits(),
            ])
        }
        _ => unwritten(sampler),
    }
}

/// The entry of a slot the title has not written (or holds no view of
/// ours): for views, a 2D null texture over zeros (its type unknown; a
/// mismatch reads nothing, id 0 faults); for samplers, a linear, clamped
/// sampler.
fn unwritten(sampler: bool) -> Entry {
    static ENTRIES: std::sync::OnceLock<[Entry; 2]> = std::sync::OnceLock::new();
    let e = ENTRIES.get_or_init(|| {
        let view = Entry { gpu: 0, view: null_texture(2, 0, false).unwrap_or(0), metadata: 0 };
        // D3D12_SAMPLER_DESC: linear, clamp, no bias, anisotropy 1, never,
        // border 0, LOD 0 to max.
        let sampler = sampler_entry([0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, f32::MAX.to_bits()]);
        [view, sampler]
    });
    e[usize::from(sampler)]
}

/// The entry of a view Metal has nothing for (D3D12's null views, made
/// with no resource, and views of textures not made): reads give 0 and
/// writes are dropped, as through D3D12's null view of that dimension, the
/// D3D12 path's `null_like`. A typed access must still find a texture of
/// the view's type and kind: through id 0 it faults or hangs the GPU.
fn null_view(desc: Option<&[u32; 10]>, unordered: bool) -> Entry {
    let (dxgi, dimension) = desc.map_or((0, 4), |d| (d[0], d[1]));
    // A buffer: no range, and a texture buffer for typed accesses.
    if dimension == 1 {
        return Entry { view: stand_in(dxgi).unwrap_or(0), ..Entry::default() };
    }
    // Metal texture types by D3D12 view dimension, as `texture_entry`, but
    // 1D as 2D: the title fills empty slots with null 1D views its shaders
    // read as 2D textures; D3D12's null views (and the console's) have no
    // type, Metal's textures do (shader validation: "Invalid texture type
    // MTLTextureType1D bound to shader, expected MTLTextureType2D").
    let kind = match dimension {
        2 => 2,
        3 => 3,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => 2,
    };
    Entry { view: null_texture(kind, dxgi, unordered).unwrap_or(0), ..Entry::default() }
}

/// A 1×1 texture of Metal type `kind` over zeros of ours, of DXGI format
/// `dxgi`'s kind (float, unsigned or signed): what null views of that type
/// name. Made once per type and kind; shaders may write the ones not
/// multisampled.
fn null_texture(kind: u64, dxgi: u32, _unordered: bool) -> Option<u64> {
    use crate::metal::format::mtl;
    static FAST_NULLS: [[AtomicU64; 3]; 9] = [const { [const { AtomicU64::new(0) }; 3] }; 9];
    static MADE_NULLS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);
    let (fk, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1usize, mtl::RGBA32_UINT),
        Some(true) => (2usize, mtl::RGBA32_SINT),
        None => (0usize, mtl::RGBA32_FLOAT),
    };
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        let id = cell.load(Ordering::Acquire);
        if id != 0 {
            return Some(id);
        }
    }
    let mut made = MADE_NULLS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(&id) = made.get(&(kind, format)) {
        if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
            cell.store(id, Ordering::Release);
        }
        return Some(id);
    }
    let multisampled = kind == 4 || kind == 8;
    let t = crate::metal::metal()?.texture(crate::metal::TextureArgs {
        kind,
        format,
        width: 1,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: if multisampled { 4 } else { 1 },
        // Shader read and write (not multisampled), pixel-format views.
        usage: 1 | 0x10 | if multisampled { 0 } else { 2 },
        // Shared: fresh pages of zeros.
        storage: 0,
        ..Default::default()
    })?;
    made.insert((kind, format), t.resource_id);
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        cell.store(t.resource_id, Ordering::Release);
    }
    Some(t.resource_id)
}

/// Views of memory the title placed itself with no title texture there
/// (`host::placed_texture`): counted, the first few logged.
static PLACED_MISSES: AtomicU64 = AtomicU64::new(0);

fn note_placed_miss(resource: &[u32; 14], desc: &[u32; 16]) {
    if PLACED_MISSES.fetch_add(1, Ordering::Relaxed) < 6 {
        tracing::warn!(?resource, ?desc, "metal: a placed texture view with no title texture at its memory");
    }
}

fn x8_alpha_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_X8_ALPHA"))
}

/// D3D12 `Shader4ComponentMapping` plus format channel-order differences as
/// Metal's packed `ViewArgs.swizzle` (0 for identity; bit 32 marks a non-identity
/// swizzle so an all-zero channel map is not mistaken for identity).
fn srv_swizzle(format: u64, mapping: u32, opaque_x8: bool) -> u64 {
    use crate::metal::format::mtl;
    // MTLTextureSwizzle: Zero=0, One=1, Red=2, Green=3, Blue=4, Alpha=5.
    let base: [u8; 4] = match format {
        // D3D12 X32_TYPELESS_G8X24_UINT / X24_TYPELESS_G8_UINT places stencil in G;
        // Metal X32_Stencil8 places stencil in R.
        mtl::X32_STENCIL8 => [0, 2, 0, 1],
        // The DXGI X channel always reads as one, before the SRV mapping.
        mtl::BGRA8_UNORM | mtl::BGRA8_UNORM_SRGB if opaque_x8 => [2, 3, 4, 1],
        // D3D12 B4G4R4A4_UNORM [B,G,R,A] vs Metal ABGR4Unorm [A,B,G,R].
        mtl::ABGR4_UNORM => [3, 4, 5, 2],
        _ => [2, 3, 4, 5],
    };
    let m = if mapping == 0 { 0x1688 } else { mapping };
    let mut ch = [0u8; 4];
    for (c, out) in ch.iter_mut().enumerate() {
        *out = match (m >> (3 * c)) & 7 {
            s @ 0..=3 => base[s as usize],
            4 => 0,
            5 => 1,
            _ => base[c],
        };
    }
    if ch == [2, 3, 4, 5] {
        0
    } else {
        u64::from(ch[0])
            | (u64::from(ch[1]) << 8)
            | (u64::from(ch[2]) << 16)
            | (u64::from(ch[3]) << 24)
            | (1u64 << 32)
    }
}

/// A texture entry for a shader-resource (or unordered-access) view of title
/// texture `resource` with D3D12 view description `desc` (none: all of it
/// in its own format): its Metal view's id. The texture is listed for the
/// uploads before submissions (`crate::metal::texture::refresh_viewed`).
/// `VICTORY_METAL_VIEW_TOP_MIP=<n>` ([`texture_entry`]): `None` unless set
/// to a whole number from 1.
fn view_top_mip() -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_METAL_VIEW_TOP_MIP").ok()?.trim().parse::<u32>().ok().filter(|&n| n >= 1)?;
        tracing::info!(n, "VICTORY_METAL_VIEW_TOP_MIP: shader views hold at most this many levels (diagnostics)");
        Some(n)
    })
}

fn texture_entry(resource: This, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Option<Entry> {
    // In the view's format where Metal views the texture's so, else the
    // memory's texture in that format.
    // The first level a 2D shader view names (`VICTORY_METAL_TEX_VIEW_LEVELS`:
    // the texture has that level and the coarser ones); other views name 0.
    let first = match desc {
        Some(d) if !unordered && d[1] == 4 => d[4],
        _ => 0,
    };
    let t = match desc.map(|d| d[0]) {
        Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as_viewed(resource, dxgi, Some(first))?,
        _ => crate::metal::texture::texture_viewed(resource, first)?,
    };
    meta.revisit = crate::metal::texture::take_deferred();
    texture_entry_of(t, resource, desc, unordered, meta)
}

/// [`texture_entry`] of the texture `t` found for `resource` (null: a mip
/// handle's texture, which has no resource object).
fn texture_entry_of(
    t: Arc<crate::metal::texture::MetalTexture>,
    resource: This,
    desc: Option<&[u32; 10]>,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Option<Entry> {
    use crate::metal::format;
    meta.cache_owner = Some(t.clone());
    if !t.target {
        meta.texture = Some(t.clone());
    }
    if format::has_depth(t.format) || format::has_stencil(t.format) {
        meta.depth = Some((t.clone(), unordered));
    }
    let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
    if unordered {
        crate::metal::texture::note_unordered(&t);
        if !resource.is_null() && crate::texback::wanted(resource) {
            meta.texback = Some(resource as usize);
        }
        // Depth/stencil textures written via compute UAV route to their writable
        // colour twin (matching `crate::twin` on D3D12, e.g. 16-bit material depth
        // and shadow-map copies).
        if format::has_depth(t.format) || format::has_stencil(t.format) {
            let twin = t.depth_twin()?;
            let (dxgi, dimension, level, slice, slices, plane) = match desc {
                Some(d) => {
                    let w = &d[2..];
                    let plane = match d[1] {
                        4 => w[1] as usize,
                        5 => w[3] as usize,
                        _ => 0,
                    };
                    let (lvl, sl, sls) = match d[1] {
                        3 | 5 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                        _ => (w[0], 0, 1),
                    };
                    (d[0], d[1], lvl, sl, sls, plane)
                }
                None => (0, 4, 0, 0, 1, 0),
            };
            let pt = twin.planes.get(plane)?;
            let kind = match dimension {
                2 => 2,
                3 => 3,
                4 => 2,
                5 => 3,
                _ => pt.kind,
            };
            let level = level.min(pt.mips.saturating_sub(1));
            let max_slices = pt.depth_or_layers.max(1);
            let slice = slice.min(max_slices.saturating_sub(1));
            let slices = if matches!(kind, 0 | 2) { 1 } else { slices.min(max_slices.saturating_sub(slice)).max(1) };
            let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
            let is_int = super::host::integer_format(pc).is_some() || matches!(pc, 22 | 47);
            let view_format = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                if pc == 0 || is_int { format::mtl::R16_UINT } else { format::mtl::R16_UNORM }
            } else if pc == 0 || is_int {
                format::mtl::R32_UINT
            } else {
                format::mtl::R32_FLOAT
            };
            let view = pt.view((view_format, kind, level, 1, slice, slices, 0))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
    }
    // Single-sample RGB9E5_FLOAT textures are backed by R32_UINT so aliased
    // UAVs can write them without remaking; default/format-0 SRVs view as RGB9E5.
    let rgb9e5_default = |res: This| -> bool {
        !unordered
            && t.format == format::mtl::R32_UINT
            && !res.is_null()
            && crate::resource::texture_memory(res).is_some_and(|(_, rd)| crate::resource::pc_format(rd.format) == 67)
    };
    let swizzle_for_view = |format, mapping, view_dxgi| {
        // The same native BGRA storage can back a BGRX or BGRA view. For a
        // default view, consult this resource rather than an aliased texture.
        let opaque_x8 = matches!(format, format::mtl::BGRA8_UNORM | format::mtl::BGRA8_UNORM_SRGB)
            && x8_alpha_enabled()
            && matches!(
                if view_dxgi == 0 {
                    crate::resource::texture_memory(resource).map_or(0, |(_, rd)| rd.format)
                } else {
                    view_dxgi
                },
                88 | 92 | 93
            );
        srv_swizzle(format, mapping, opaque_x8)
    };
    let Some(d) = desc else {
        crate::metal::texture::note_viewed_mip(&t, 0);
        crate::metal::texture::note_view_made(&t, None);
        let format = if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format };
        let swizzle = if unordered { 0 } else { swizzle_for_view(format, 0x1688, 0) };
        if format != t.format || swizzle != 0 {
            let slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
            let view = t.view((format, t.kind, 0, t.mips, 0, slices, swizzle))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
        return Some(Entry { gpu: 0, view: t.resource_id, metadata: 0 });
    };
    let (dxgi, dimension) = (d[0], d[1]);
    // Metal texture types by D3D12 view dimension (SRV and UAV numbering
    // agree for these): 1D/1D array are backed by 2D/2D array of height 1
    // because Apple's Metal Shader Converter lowers DXIL Texture1D/1DArray
    // accesses to texture2d / texture2d_array; 2D, 2D array, 2D MS, 2D MS
    // array, 3D, cube, cube array.
    let raw_kind = match dimension {
        2 => 2,
        3 => 3,
        4 => 2,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => t.kind,
    };
    let kind = if t.kind == 7 { 7 } else { raw_kind };
    // The view's mips and slices: SRVs (most detailed mip, mip count, then
    // first slice and count for arrays) from word 4; UAVs (one mip, then
    // first slice and count) from word 2.
    let (level, levels, slice, slices) = if unordered {
        let w = &d[2..];
        match dimension {
            3 | 5 => (w[0], 1, w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
            _ => (w[0], 1, 0, 1),
        }
    } else {
        let w = &d[4..];
        let levels = |first: u32, n: u32| all(n, t.mips.saturating_sub(first)).min(t.mips.saturating_sub(first)).max(1);
        match dimension {
            3 | 5 => (w[0], levels(w[0], w[1]), w[2], all(w[3], t.depth_or_layers.saturating_sub(w[2]))),
            7 => (0, 1, w[0], all(w[1], t.depth_or_layers.saturating_sub(w[0]))),
            6 => (0, 1, 0, 1),
            10 => (w[0], levels(w[0], w[1]), w[2], all(w[3].saturating_mul(6), t.depth_or_layers.saturating_sub(w[2]))),
            9 => (w[0], levels(w[0], w[1]), 0, 6.min(t.depth_or_layers)),
            _ => (w[0], levels(w[0], w[1]), 0, 1),
        }
    };
    // Clamp level/levels and slice/slices to the texture's actual extents:
    // console/D3D12 descriptors frequently pass 15 / 4095 for "all remaining".
    let level = level.min(t.mips.saturating_sub(1));
    let levels = levels.min(t.mips.saturating_sub(level)).max(1);
    crate::metal::texture::note_view_made(&t, Some(level));
    meta.level = level.min(3) as u8;
    // `VICTORY_METAL_VIEW_TOP_MIP=<n>` (diagnostics, off by default): shader
    // views hold at most `n` levels from their most detailed one, so a far or
    // grazing look samples the finest levels (aliasing) instead of the
    // coarse ones: tells whether texture garbage seen only at a distance
    // lives in a texture's coarse levels.
    let levels = match view_top_mip() {
        Some(n) if !unordered => levels.min(n),
        _ => levels,
    };
    let max_slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
    let slice = if t.kind == 7 { 0 } else { slice.min(max_slices.saturating_sub(1)) };
    let avail = max_slices.saturating_sub(slice).max(1);
    let mut slices = if t.kind == 7 || matches!(kind, 0 | 2 | 4) { 1 } else { slices.min(avail).max(1) };
    if kind == 5 {
        if avail < 6 {
            return None;
        }
        slices = 6;
    } else if kind == 6 {
        if avail < 6 {
            return None;
        }
        slices = (slices / 6).max(1) * 6;
    }
    let requested = if dxgi == 0 { format::mtl::INVALID } else { format::pixel(crate::resource::pc_format(dxgi)) };
    let format = if t.format == format::mtl::DEPTH32_FLOAT_STENCIL8 && requested == format::mtl::X32_STENCIL8 {
        format::mtl::X32_STENCIL8
    } else if dxgi == 0 {
        if rgb9e5_default(resource) { format::mtl::RGB9E5_FLOAT } else { t.format }
    } else if format::has_depth(t.format) || format::has_stencil(t.format) || requested == format::mtl::INVALID {
        t.format
    } else {
        requested
    };
    let swizzle = if unordered { 0 } else { swizzle_for_view(format, d[2], dxgi) };
    let Some(view) = t.view((format, kind, level, levels, slice, slices, swizzle)) else {
        static VIEW_FAILS: AtomicU64 = AtomicU64::new(0);
        if VIEW_FAILS.fetch_add(1, Ordering::Relaxed) < 12 {
            tracing::warn!(
                t_fmt = t.format, t_kind = t.kind, t_mips = t.mips, t_layers = t.depth_or_layers,
                format, kind, level, levels, slice, slices, swizzle = format_args!("{swizzle:#x}"),
                unordered, ?d, "metal: texture_entry view failed"
            );
        }
        return None;
    };
    crate::metal::texture::note_viewed_mip(&t, level);
    let min_lod_bits = if unordered {
        0u32
    } else {
        let w = &d[4..];
        let raw = match dimension {
            2 | 8 | 9 => w[2],
            4 => w[3],
            3 | 10 => w[4],
            5 => w[5],
            _ => 0,
        };
        let clamp = f32::from_bits(raw);
        crate::metal::texture::note_lod_clamp(&t, clamp);
        crate::metal::texture::note_view_words(&t, d);
        if clamp.is_finite() && clamp > 0.0 {
            (clamp - level as f32).max(0.0).to_bits()
        } else {
            0
        }
    };
    Some(Entry { gpu: 0, view: view.resource_id, metadata: u64::from(min_lod_bits) })
}

/// A buffer view's entry: `len` bytes of title memory at `at`, as view
/// description `desc` (none: all of it) of a shader-resource or unordered
/// view says. Typed views are counted: made as raw ones for now.
fn buffer_view(at: u64, len: u64, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Entry {
    let (offset, size) = desc.map_or((0, len), |d| buffer_range(d, unordered, len));
    if size == 0 {
        // An empty view must not resolve the byte immediately after its
        // resource, which may already belong to another wrapped allocation.
        let view = stand_in(desc.map_or(0, |d| d[0])).unwrap_or(0);
        meta.null_view = view;
        return Entry { view, ..Entry::default() };
    }
    // Shaders may reach it at computed addresses too (`crate::metal::pages`).
    pages::name_holding(at + offset, size);
    // A typed view (a format, neither raw nor structured): a texture buffer
    // in its format, starting where the view does.
    let typed = desc.filter(|d| {
        let words = if unordered { 2 } else { 4 };
        d[1] == 1 && d[0] != 0 && d[8] & 1 == 0 && d[words + 3] == 0
    });
    let place = crate::metal::memory::translate(at + offset, size);
    let entry = match place {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            if typed.is_none() && (p.left as u64) < size {
                // Cut short: the slot is made again when the rest arrives.
                meta.missed_va = cut_waits_on(at + offset, size);
            }
            Entry { gpu: p.gpu, view: 0, metadata: size.min(p.left as u64) & 0xffff_ffff }
        }
        None => {
            if at + offset != 0 {
                meta.missed_va = at + offset;
            }
            Entry::default()
        }
    };
    // What the slot takes when its wrap goes: a stand-in, typed or not.
    let stand = stand_in(desc.map_or(0, |d| d[0])).unwrap_or(0);
    meta.null_view = stand;
    if let Some(d) = typed {
        match typed_view(place, at + offset, size, d[0], unordered, meta) {
            Ok(id) => return Entry { view: id, ..entry },
            // A typed access must find a texture buffer: id 0 faults the GPU
            // where D3D12's null view takes it. A stand-in of the format's
            // kind reads 0 and takes the writes.
            Err(why) => {
                if why == 3 && at + offset != 0 {
                    meta.missed_va = at + offset;
                }
                return Entry { view: stand, ..entry };
            }
        }
    }
    // A raw or structured view: the console keeps a format in every buffer
    // descriptor, and shaders may issue typed accesses through views described
    // as raw or structured. A stand-in texture buffer prevents a GPU fault.
    Entry { view: stand, ..entry }
}

/// The default float stand-in texture buffer resource id (0 if unavailable).
pub(crate) fn stand_in_default() -> u64 {
    stand_in(0).unwrap_or(0)
}

/// A texture buffer typed accesses may go through where a view has none of
/// its own, for DXGI format `dxgi`'s kind (float, unsigned or signed
/// integer): 64K texels of four 32-bit channels over zeros of ours, made
/// once per kind.
fn stand_in(dxgi: u32) -> Option<u64> {
    use crate::metal::format::mtl;
    static STAND_INS: [std::sync::OnceLock<Option<(crate::metal::pages::Ours, u64)>>; 3] =
        [const { std::sync::OnceLock::new() }; 3];
    let (kind, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1, mtl::RGBA32_UINT),
        Some(true) => (2, mtl::RGBA32_SINT),
        None => (0, mtl::RGBA32_FLOAT),
    };
    STAND_INS[kind]
        .get_or_init(|| {
            const TEXELS: u64 = 1 << 16;
            let zeros = crate::metal::pages::Ours::new((TEXELS * 16) as usize)?;
            let v = crate::metal::metal()?.buffer_view(zeros.handle(), 0, TEXELS, format, 16)?;
            Some((zeros, v.resource_id))
        })
        .as_ref()
        .map(|(_, id)| *id)
}

/// Sharded by wrap instance id: typed buffer views keyed by `wrap_id` ->
/// `(buffer handle, offset in it, texels, Metal format) -> (view handle, resource id)`.
/// Keying by `wrap_id` makes [`wrap_gone`] O(1) instead of scanning the shard.
const TYPED_SHARDS: usize = 16;
type TypedKey = (Handle, u64, u64, u64);
type TypedMap = HashMap<u64, HashMap<TypedKey, (Handle, u64)>>;
static TYPED: [RwLock<Option<TypedMap>>; TYPED_SHARDS] = [const { RwLock::new(None) }; TYPED_SHARDS];

#[inline]
fn typed_shard(wrap_id: u64) -> &'static RwLock<Option<TypedMap>> {
    &TYPED[(wrap_id as usize) & (TYPED_SHARDS - 1)]
}

/// Shadow typed SRV buffers for formats Metal lacks natively (`RGB32` `dxgi=6/7/8`,
/// widened 12->16 B/element to `RGBA32`) and for unaligned (`offset % 16 != 0`)
/// typed SRVs. Keyed by `wrap_id` so [`wrap_gone`] releases them in O(1).
struct ShadowTyped {
    view_handle: Handle,
    buf: ShadowBuf,
    resource_id: u64,
    /// Bytes of its buffer (a 64 KiB multiple) and of the data it holds.
    alloc_bytes: usize,
    data_bytes: usize,
    /// What it copies, for `VICTORY_METAL_SHADOW_REFRESH`: the title's bytes (address and length), where they go
    /// (the CPU address of its piece of the buffer) and the fourth word of a widened RGB32 element.
    source: (u64, usize, usize, Option<u32>),
}

type ShadowKey = (u64, u64, u32);
type ShadowMap = HashMap<u64, HashMap<ShadowKey, ShadowTyped>>;
static SHADOW_TYPED: RwLock<Option<ShadowMap>> = RwLock::new(None);
static SHADOW_TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// mac: bytes of the live shadows' buffers and of their data, for the frame
/// summary (they leave only with their wrap, so long-lived wraps keep them).
static SHADOW_TYPED_BYTES: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

/// Where a shadow's bytes live: a buffer of its own, or a piece of a slab.
#[derive(Clone, Copy)]
enum ShadowBuf {
    Own(Handle),
    Slab(u64),
}

/// mac: small shadows packed into shared slabs (`VICTORY_METAL_SHADOW_SLABS=1`,
/// off by default). A shadow buffer of its own is a 64 KiB multiple (so the
/// bridge suballocates it from `buf_heaps`), while the shadows the city makes
/// hold about 1.3 KB each: on a 24 GB M5 Pro 6,639 of them held 8 MiB of data
/// in 415 MiB, growing about 50 MiB a minute until the GPU working set was
/// full (out-of-memory command buffers after ~40 minutes). Packed at
/// [`SLAB_ALIGN`] steps they take about what they hold. A slab goes once it is
/// no longer the one being filled and its last shadow has gone (with the
/// shadows' views, through the same burial: after in-flight GPU work).
const SLAB_BYTES: usize = 4 << 20;
/// Larger shadows keep a buffer of their own.
const SLAB_MAX: usize = 256 << 10;
/// Offset step inside a slab (a texture buffer's offset needs at most this).
const SLAB_ALIGN: usize = 256;

struct Slab {
    handle: Handle,
    cpu: usize,
    used: usize,
    live: usize,
}

#[derive(Default)]
struct Slabs {
    current: Option<u64>,
    next: u64,
    all: HashMap<u64, Slab>,
}

static SLABS: Mutex<Option<Slabs>> = Mutex::new(None);

fn slabs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_SHADOW_SLABS").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_METAL_SHADOW_SLABS=1: shadow typed views of up to 256 KiB packed into 4 MiB slabs");
        }
        on
    })
}

/// A piece of `bytes` (at most [`SLAB_MAX`]) of a slab: (slab id, buffer,
/// offset, CPU address). A slab given up here and already empty is buried.
fn slab_take(m: &crate::metal::Metal, bytes: usize) -> Option<(u64, Handle, usize, usize)> {
    let mut gone = None;
    let taken = {
        let mut guard = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let s = guard.get_or_insert_with(Slabs::default);
        let fits = s.current.and_then(|id| s.all.get(&id).map(|sl| (id, sl.used.next_multiple_of(SLAB_ALIGN)))).filter(|&(_, at)| at + bytes <= SLAB_BYTES);
        let (id, at) = match fits {
            Some(f) => f,
            None => {
                let b = m.new_buffer(SLAB_BYTES)?;
                if let Some(old) = s.current.take()
                    && s.all.get(&old).is_some_and(|sl| sl.live == 0)
                {
                    gone = s.all.remove(&old).map(|sl| sl.handle);
                }
                let id = s.next;
                s.next += 1;
                s.all.insert(id, Slab { handle: b.handle, cpu: b.cpu, used: 0, live: 0 });
                s.current = Some(id);
                (id, 0)
            }
        };
        let sl = s.all.get_mut(&id)?;
        sl.used = at + bytes;
        sl.live += 1;
        Some((id, sl.handle, at, sl.cpu + at))
    };
    if let Some(h) = gone {
        crate::metal::memory::bury(h);
    }
    taken
}

/// A shadow in slab `id` has gone: the slab's buffer, to bury, if that was
/// its last and it is no longer being filled.
fn slab_give(id: u64) -> Option<Handle> {
    let mut guard = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_mut()?;
    let sl = s.all.get_mut(&id)?;
    sl.live = sl.live.saturating_sub(1);
    if sl.live == 0 && s.current != Some(id) {
        return s.all.remove(&id).map(|sl| sl.handle);
    }
    None
}

/// The buffer handles to bury once a shadow with this backing has gone.
fn shadow_buf_gone(buf: ShadowBuf) -> Option<Handle> {
    match buf {
        ShadowBuf::Own(h) => Some(h),
        ShadowBuf::Slab(id) => slab_give(id),
    }
}

/// (count, buffer bytes, data bytes) of the live shadow typed views.
pub(crate) fn shadow_typed_live() -> (usize, usize, usize) {
    (
        SHADOW_TYPED_COUNT.load(Ordering::Relaxed),
        SHADOW_TYPED_BYTES[0].load(Ordering::Relaxed),
        SHADOW_TYPED_BYTES[1].load(Ordering::Relaxed),
    )
}

/// Copies (or widens 12->16 B/element when `widen_w` is `Some`) `src_bytes`
/// from title memory `address` into shared Metal buffer memory `dst_cpu`.
fn fill_shadow_typed(address: u64, src_bytes: usize, dst_cpu: usize, widen_w: Option<u32>, tmp: &mut Vec<u8>) -> bool {
    tmp.resize(src_bytes, 0);
    if !crate::host::read_into(address as *const u8, &mut tmp[..src_bytes]) {
        return false;
    }
    if let Some(w) = widen_w {
        let count = src_bytes / 12;
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `count * 16` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u32, count * 4) };
        for i in 0..count {
            let s = i * 12;
            dst[i * 4] = u32::from_le_bytes(tmp[s..s + 4].try_into().unwrap());
            dst[i * 4 + 1] = u32::from_le_bytes(tmp[s + 4..s + 8].try_into().unwrap());
            dst[i * 4 + 2] = u32::from_le_bytes(tmp[s + 8..s + 12].try_into().unwrap());
            dst[i * 4 + 3] = w;
        }
    } else {
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `src_bytes` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u8, src_bytes) };
        dst.copy_from_slice(&tmp[..src_bytes]);
    }
    true
}

fn shadow_typed_view(
    wrap_id: u64,
    address: u64,
    src_bytes: u64,
    dxgi: u32,
    mtl_format: u64,
    texels: u64,
    dst_elem_bytes: u64,
    widen_w: Option<u32>,
) -> Result<u64, usize> {
    const MAX_SHADOW_BYTES: u64 = 16 << 20;
    let dst_bytes = texels.checked_mul(dst_elem_bytes).ok_or(0usize)?;
    if src_bytes == 0 || dst_bytes == 0 || dst_bytes > MAX_SHADOW_BYTES {
        return Err(0);
    }
    let key = (address, src_bytes, dxgi);
    if let Some(id) = SHADOW_TYPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&wrap_id))
        .and_then(|w| w.get(&key))
        .map(|s| s.resource_id)
    {
        return Ok(id);
    }
    let m = crate::metal::metal().ok_or(4usize)?;
    let packed = (slabs_on() && (dst_bytes as usize) <= SLAB_MAX)
        .then(|| slab_take(m, (dst_bytes as usize).next_multiple_of(SLAB_ALIGN)))
        .flatten();
    let (backing, handle, offset, cpu, alloc_len) = match packed {
        Some((id, handle, offset, cpu)) => (ShadowBuf::Slab(id), handle, offset, cpu, (dst_bytes as usize).next_multiple_of(SLAB_ALIGN)),
        None => {
            // 64 KiB multiple so `make_buffer` suballocates from `buf_heaps` with no residency churn.
            let alloc_len = (dst_bytes as usize).next_multiple_of(65536);
            let buf = m.new_buffer(alloc_len).ok_or(4usize)?;
            (ShadowBuf::Own(buf.handle), buf.handle, 0, buf.cpu, alloc_len)
        }
    };
    let mut tmp = Vec::new();
    let _ = fill_shadow_typed(address, src_bytes as usize, cpu, widen_w, &mut tmp);
    let Some(v) = m.buffer_view(handle, offset as u64, texels, mtl_format, dst_elem_bytes) else {
        if let Some(h) = shadow_buf_gone(backing) {
            crate::metal::memory::bury(h);
        }
        return Err(4);
    };
    let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
    let entry = guard.get_or_insert_with(HashMap::new).entry(wrap_id).or_default();
    if let Some(existing) = entry.get(&key) {
        crate::metal::memory::bury_view(v.handle);
        if let Some(h) = shadow_buf_gone(backing) {
            crate::metal::memory::bury(h);
        }
        return Ok(existing.resource_id);
    }
    let id = v.resource_id;
    entry.insert(
        key,
        ShadowTyped {
            view_handle: v.handle,
            buf: backing,
            resource_id: id,
            alloc_bytes: alloc_len,
            data_bytes: dst_bytes as usize,
            source: (address, src_bytes as usize, cpu, widen_w),
        },
    );
    SHADOW_GENERATION.fetch_add(1, Ordering::Relaxed);
    SHADOW_TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
    SHADOW_TYPED_BYTES[0].fetch_add(alloc_len, Ordering::Relaxed);
    SHADOW_TYPED_BYTES[1].fetch_add(dst_bytes as usize, Ordering::Relaxed);
    Ok(id)
}

// The refresh below is ported from sahib453/WinMac (GPL-3.0-or-later), crates/winmac-gpu/src/descriptor/metal.rs.
// Their numbers are from a 24 GB M5 Pro.

/// mac: `VICTORY_METAL_SHADOW_REFRESH=1` (off until measured): every live shadow typed view is copied again from
/// title memory before each submission. A shadow is otherwise filled once, when its view is first made, and each later
/// view of the same address, size and format is given that copy: a typed view the title rewrites every frame (a ring
/// of per-frame slots, read through an RGB32 or an unaligned view) kept the bytes of the frame it was first made in.
/// Under 1 MiB of shadows at the night save.
///
/// mac: `1` reads each shadow with a `ReadProcessMemory` call of its own (a system call through Wine and Rosetta);
/// the shadows leave only with their wrap, and the title submits 7 to 18 times a frame. In scenes with many shadows
/// (10-15k) the refresh took 65 of an 85 ms frame on the title's render thread. `VICTORY_METAL_SHADOW_REFRESH=spans`
/// copies the same, every
/// shadow before every submission, with one call for each run of shadows lying within [`SPAN_GAP`] bytes of one
/// another ([`plan_spans`]; a run whose read fails is read shadow by shadow), and writes a shadow's buffer only where
/// its bytes changed. Measured in the same scenes: 10.9k shadows in 1.9k
/// runs, the frame GPU-bound again (47 ms, against 85 with `1`). (A refresh of only the shadows that changed lately was
/// tried and dropped: nearly every shadow changes within seconds, and the few left out showed stale bytes, textures
/// flashing.)
pub(crate) fn refresh_shadow_typed() {
    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Off,
        All,
        Spans,
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_SHADOW_REFRESH").as_deref() {
        Ok("1") => {
            tracing::info!("VICTORY_METAL_SHADOW_REFRESH=1: shadow typed views are copied again from title memory before each submission");
            Mode::All
        }
        Ok("spans") => {
            tracing::info!(
                "VICTORY_METAL_SHADOW_REFRESH=spans: shadow typed views are copied again from title memory before each submission, one read for each run of shadows within {SPAN_GAP} bytes"
            );
            Mode::Spans
        }
        _ => Mode::Off,
    });
    if mode == Mode::Off || SHADOW_TYPED_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let guard = SHADOW_TYPED.read().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_ref() else { return };
    if mode == Mode::All {
        let mut tmp = Vec::new();
        for shadows in map.values() {
            for s in shadows.values() {
                let (address, len, cpu, widen) = s.source;
                let _ = fill_shadow_typed(address, len, cpu, widen, &mut tmp);
            }
        }
        return;
    }
    // One refresh at a time uses the plan (refreshes from two queues wrote the same buffers before, too).
    let mut plan = SHADOW_PLAN.lock().unwrap_or_else(|e| e.into_inner());
    let plan = &mut *plan;
    // The generation moves under the write lock with every shadow made or gone, so read here under the read lock it
    // tells whether the plan's buffers are all still live.
    let generation = SHADOW_GENERATION.load(Ordering::Relaxed);
    if plan.generation != Some(generation) {
        plan.items.clear();
        for shadows in map.values() {
            plan.items.extend(shadows.values().map(|s| s.source));
        }
        plan.spans = plan_spans(&mut plan.items);
        plan.generation = Some(generation);
    }
    let (mut calls, mut bytes, mut changed) = (0u64, 0u64, 0u64);
    for &(start, len, ref range) in &plan.spans {
        plan.tmp.resize(len, 0);
        calls += 1;
        bytes += len as u64;
        let whole = crate::host::read_into(start as *const u8, &mut plan.tmp[..len]);
        for &(address, n, cpu, widen) in &plan.items[range.clone()] {
            let src = if whole {
                let at = (address - start) as usize;
                &plan.tmp[at..at + n]
            } else {
                // A page of the run is not readable: each shadow alone, as `1` reads them.
                calls += 1;
                plan.one.resize(n, 0);
                if !crate::host::read_into(address as *const u8, &mut plan.one[..n]) {
                    continue;
                }
                &plan.one[..n]
            };
            let dst_len = widen.map_or(n, |_| n / 12 * 16);
            // SAFETY: `cpu` is a live shadow's Metal shared buffer memory of at least `dst_len` bytes: the plan was
            // made at this generation, and the read lock keeps every shadow of it from going meanwhile.
            let dst = unsafe { std::slice::from_raw_parts_mut(cpu as *mut u8, dst_len) };
            changed += copy_if_changed(src, dst, widen) as u64;
        }
    }
    let note = (plan.items.len(), plan.spans.len(), calls, bytes, changed);
    drop(guard);
    shadow_refresh_note(note);
}

/// mac: shadows lying closer than this to the run before them are read with it (`VICTORY_METAL_SHADOW_REFRESH=spans`).
const SPAN_GAP: u64 = 4096;
/// A run is not made longer than this (bytes), unless one shadow alone is.
const SPAN_MAX: u64 = 1 << 20;

/// Moves with every shadow made or gone, under `SHADOW_TYPED`'s write lock.
static SHADOW_GENERATION: AtomicU64 = AtomicU64::new(0);

/// The shadows sorted by address and their runs, made again when the generation moves.
struct ShadowPlan {
    generation: Option<u64>,
    items: Vec<(u64, usize, usize, Option<u32>)>,
    spans: Vec<(u64, usize, std::ops::Range<usize>)>,
    tmp: Vec<u8>,
    one: Vec<u8>,
}
static SHADOW_PLAN: Mutex<ShadowPlan> =
    Mutex::new(ShadowPlan { generation: None, items: Vec::new(), spans: Vec::new(), tmp: Vec::new(), one: Vec::new() });

/// Sorts `items` (title address, bytes, ...) by address and cuts them into runs read with one call: (start, bytes,
/// the items in it). A shadow joins the run before it when it starts within [`SPAN_GAP`] of its end and the run stays
/// within [`SPAN_MAX`]; shadows may overlap.
fn plan_spans<T>(items: &mut [(u64, usize, usize, T)]) -> Vec<(u64, usize, std::ops::Range<usize>)> {
    items.sort_unstable_by_key(|i| i.0);
    let mut spans: Vec<(u64, usize, std::ops::Range<usize>)> = Vec::new();
    for (k, item) in items.iter().enumerate() {
        let end = item.0 + item.1 as u64;
        if let Some(last) = spans.last_mut() {
            let last_end = last.0 + last.1 as u64;
            if item.0 <= last_end.saturating_add(SPAN_GAP) && end.max(last_end) - last.0 <= SPAN_MAX {
                last.1 = (end.max(last_end) - last.0) as usize;
                last.2.end = k + 1;
                continue;
            }
        }
        spans.push((item.0, item.1, k..k + 1));
    }
    spans
}

/// Puts the title's bytes `src` into a shadow's `dst` (widened 12 -> 16 bytes an element, the fourth word `w`, when
/// `widen` is `Some(w)`) if they differ from what it holds: whether they did.
fn copy_if_changed(src: &[u8], dst: &mut [u8], widen: Option<u32>) -> bool {
    match widen {
        None => {
            let dst = &mut dst[..src.len()];
            if dst == src {
                return false;
            }
            dst.copy_from_slice(src);
            true
        }
        Some(w) => {
            let mut changed = false;
            for (s, d) in src.chunks_exact(12).zip(dst.chunks_exact_mut(16)) {
                if d[..12] != *s || d[12..] != w.to_le_bytes() {
                    d[..12].copy_from_slice(s);
                    d[12..].copy_from_slice(&w.to_le_bytes());
                    changed = true;
                }
            }
            changed
        }
    }
}

/// `VICTORY_METAL_SHADOW_REFRESH=spans`: a line every 4096 refreshes, of the last one's shadows and runs and the
/// average reads, bytes and changed shadows a refresh since the line before.
fn shadow_refresh_note((shadows, spans, calls, bytes, changed): (usize, usize, u64, u64, u64)) {
    static SUMS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let refresh = SUMS[0].fetch_add(1, Ordering::Relaxed) + 1;
    SUMS[1].fetch_add(calls, Ordering::Relaxed);
    SUMS[2].fetch_add(bytes, Ordering::Relaxed);
    SUMS[3].fetch_add(changed, Ordering::Relaxed);
    if refresh % 4096 == 0 {
        let per = |i: usize| SUMS[i].swap(0, Ordering::Relaxed) as f64 / 4096.0;
        let (calls, bytes, changed) = (per(1), per(2), per(3));
        tracing::info!(
            "metal shadow refresh: {shadows} shadows in {spans} runs; a refresh over the last 4096: {calls:.0} reads, {:.2} MiB, {changed:.0} shadows changed",
            bytes / 1048576.0
        );
    }
}

/// A texture buffer for a typed view of `size` bytes of title memory at
/// `address` in DXGI format `dxgi`: its resource id. Widens `RGB32` SRVs
/// (`dxgi=6/7/8`) to `RGBA32`, clamps to the available contiguous wrap prefix,
/// and shadows unaligned (`offset % 16 != 0`) typed SRVs so shaders read real
/// data instead of zeros.
fn typed_view(
    place: Option<crate::metal::memory::Place>,
    address: u64,
    size: u64,
    dxgi: u32,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Result<u64, usize> {
    use crate::metal::format;
    let pc = crate::resource::pc_format(dxgi);
    let (bytes, block) = crate::resource::element(dxgi).ok_or(0usize)?;
    if bytes == 0 || size < bytes {
        return Err(0);
    }
    if block != 1 {
        return Err(1);
    }
    let Some(place) = place else {
        if address >= 0x10000 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                tracing::warn!(address = format_args!("{address:#x}"), size, dxgi, "metal: a typed view outside any wrap");
            }
        }
        return Err(3);
    };
    let avail = place.left as u64;
    if avail < size {
        // Re-mirror this slot if tail pages arrive later, while reading the valid prefix now.
        if address != 0 {
            meta.missed_va = address.saturating_add(avail);
        }
        if avail < bytes {
            return Err(3);
        }
    }
    let effective = size.min(avail);
    // 3-channel 32-bit typed SRVs (`R32G32B32_FLOAT/UINT/SINT`, dxgi=6/7/8):
    // Metal has no 96-bit texture buffer format, so widen to RGBA32 (matching D3D12).
    if matches!(pc, 6..=8) {
        if unordered {
            return Err(0);
        }
        let (mtl_fmt, w) = match pc {
            6 => (format::mtl::RGBA32_FLOAT, 1.0f32.to_bits()),
            7 => (format::mtl::RGBA32_UINT, 1u32),
            _ => (format::mtl::RGBA32_SINT, 1u32),
        };
        let texels = effective / 12;
        return shadow_typed_view(place.wrap_id, address, texels * 12, dxgi, mtl_fmt, texels, 16, Some(w));
    }
    let format = format::pixel(pc);
    if format == format::mtl::INVALID {
        return Err(0);
    }
    let width = effective / bytes;
    if place.offset % 16 != 0 {
        if unordered {
            return Err(2);
        }
        return shadow_typed_view(place.wrap_id, address, width * bytes, dxgi, format, width, bytes, None);
    }
    let key = (place.handle, place.offset, width, format);
    let shard = typed_shard(place.wrap_id);
    if let Some(&(_, id)) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&place.wrap_id))
        .and_then(|w| w.get(&key))
    {
        return Ok(id);
    }
    let mut typed = shard.write().unwrap_or_else(|e| e.into_inner());
    let by_wrap = typed.get_or_insert_with(HashMap::new).entry(place.wrap_id).or_default();
    if let Some(&(_, id)) = by_wrap.get(&key) {
        return Ok(id);
    }
    let v = crate::metal::metal().and_then(|m| m.buffer_view(place.handle, place.offset, width, format, bytes)).ok_or(4usize)?;
    by_wrap.insert(key, (v.handle, v.resource_id));
    Ok(v.resource_id)
}

/// Wrap instance `wrap_id` is released (`crate::metal::memory`): the slots
/// made from it are made null, and its typed views are removed in O(1) and
/// returned to be buried once in-flight GPU work finishes.
pub(crate) fn wrap_gone(wrap_id: u64) -> Vec<Handle> {
    forget_uses(wrap_id);
    let mut views = Vec::new();
    if let Some(removed) = typed_shard(wrap_id)
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&wrap_id))
    {
        views.extend(removed.into_values().map(|(view, _)| view));
    }
    // The generation moves under the write lock, so a refresh's plan never holds a shadow that has gone.
    let removed = (SHADOW_TYPED_COUNT.load(Ordering::Relaxed) != 0)
        .then(|| {
            let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
            let removed = guard.as_mut().and_then(|m| m.remove(&wrap_id));
            if removed.is_some() {
                SHADOW_GENERATION.fetch_add(1, Ordering::Relaxed);
            }
            removed
        })
        .flatten();
    if let Some(removed) = removed {
        SHADOW_TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        for s in removed.into_values() {
            SHADOW_TYPED_BYTES[0].fetch_sub(s.alloc_bytes, Ordering::Relaxed);
            SHADOW_TYPED_BYTES[1].fetch_sub(s.data_bytes, Ordering::Relaxed);
            views.push(s.view_handle);
            views.extend(shadow_buf_gone(s.buf));
        }
    }
    views
}

/// `VICTORY_METAL_CUT_WAITS=0` turns it off. A
/// view whose range wraps hold only the start of is cut at the end of its
/// first wrap, and its slot kept that cut for good though the rest was
/// wrapped a moment later: a shader that read past the cut read nothing
/// (seen: lamps that stop lighting, light that pulses, by the luck of
/// when pages were wrapped). The address such a slot waits on: the first of
/// the range no wrap holds. A wrap arriving there has the slot made again,
/// as a typed view's is ([`wraps_arrived`]). 0 where wraps hold all of it.
fn cut_waits_on(address: u64, size: u64) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if address == 0 || !*ON.get_or_init(|| std::env::var_os("VICTORY_METAL_CUT_WAITS").is_none_or(|v| v != "0")) {
        return 0;
    }
    let gap = crate::metal::memory::first_gap(address, size).unwrap_or(0);
    if gap != 0 {
        // Told at 1, 2, 4, ... of them.
        static CUT: AtomicU64 = AtomicU64::new(0);
        let n = CUT.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                address = format_args!("{address:#x}"),
                size,
                have = gap - address,
                "metal: a buffer view is cut short where the wraps end and waits for the rest"
            );
        }
    }
    gap
}

/// A buffer entry for `size` bytes of title memory at `address`: its GPU
/// address and size, or null where no wrap holds it.
fn buffer(address: u64, size: u64, meta: &mut SlotMeta) -> Entry {
    let view = stand_in(0).unwrap_or(0);
    match crate::metal::memory::translate(address, size) {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            meta.null_view = view;
            if (p.left as u64) < size {
                // Cut short: the slot is made again when the rest arrives.
                meta.missed_va = cut_waits_on(address, size);
            }
            Entry { gpu: p.gpu, view, metadata: size.min(p.left as u64) & 0xffff_ffff }
        }
        None => {
            if address != 0 {
                meta.missed_va = address;
            }
            Entry { gpu: 0, view, metadata: 0 }
        }
    }
}

/// Metal sampler states by D3D12 description, made once each.
static SAMPLERS: Mutex<Option<HashMap<[u32; 13], (Handle, u64)>>> = Mutex::new(None);

/// A sampler entry for a D3D12 sampler description (as 13 words: filter,
/// address U V W, LOD bias, anisotropy, compare, border RGBA, LOD min and
/// max): the Metal sampler's id, and its LOD bias in the metadata.
fn sampler_entry(words: [u32; 13]) -> Entry {
    let mut map = SAMPLERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let id = match map.get(&words) {
        Some(&(_, id)) => id,
        None => {
            let Some(m) = crate::metal::metal() else { return Entry::default() };
            let Some(s) = m.sampler(sampler_args(&words)) else { return Entry::default() };
            map.insert(words, (s.handle, s.resource_id));
            s.resource_id
        }
    };
    Entry { gpu: id, view: 0, metadata: u64::from(words[4]) }
}

/// The table Apple's converter adds after a root signature's parameters
/// when it has static samplers (its reflection: a `Table` of slot and space
/// −1 at the end of the top-level argument buffer): a sampler entry per
/// static sampler, in the root signature's order, as heap entries are. The
/// shaders read it for the samplers they do not make constant; without it
/// they read a pointer from past the arguments (shader validation: a load
/// at offset 32 of a 32-byte argument buffer). Tables are shared by every
/// pipeline with the same samplers; their GPU address.
pub(crate) fn static_sampler_table(samplers: &[victory_shader::emit::root::RootSampler]) -> Option<u64> {
    if samplers.is_empty() {
        return None;
    }
    // D3D12_SAMPLER_DESC words: the filter the host takes, address modes,
    // LOD bias, anisotropy, comparison, border colour, LOD range.
    let words: Vec<[u32; 13]> = samplers
        .iter()
        .map(|r| {
            let s = &r.sampler;
            // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black,
            // opaque white (and their integer forms).
            let border = match s.border {
                1 | 3 => [0.0, 0.0, 0.0, 1.0],
                2 | 4 => [1.0, 1.0, 1.0, 1.0],
                _ => [0.0f32; 4],
            };
            [
                r.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                border[0].to_bits(),
                border[1].to_bits(),
                border[2].to_bits(),
                border[3].to_bits(),
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        })
        .collect();
    struct Tables {
        made: HashMap<Vec<[u32; 13]>, u64>,
        blocks: Vec<pages::Ours>,
        used: usize,
    }
    static TABLES: Mutex<Option<Tables>> = Mutex::new(None);
    const BLOCK: usize = 1 << 20;
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let t = tables.get_or_insert_with(|| Tables { made: HashMap::new(), blocks: Vec::new(), used: BLOCK });
    if let Some(&gpu) = t.made.get(&words) {
        return Some(gpu);
    }
    let bytes = words.len() * size_of::<Entry>();
    if bytes > BLOCK {
        return None;
    }
    if t.used + bytes > BLOCK {
        t.blocks.push(pages::Ours::new(BLOCK)?);
        t.used = 0;
    }
    let block = t.blocks.last()?;
    for (i, w) in words.iter().enumerate() {
        let e = sampler_entry(*w);
        // SAFETY: inside the block: `used + bytes` fits.
        unsafe { block.at.add(t.used).cast::<Entry>().add(i).write(e) };
    }
    let gpu = block.gpu + t.used as u64;
    t.used += bytes;
    t.made.insert(words, gpu);
    Some(gpu)
}

/// A D3D12 sampler description as Metal's.
fn sampler_args(w: &[u32; 13]) -> SamplerArgs {
    let filter = w[0];
    let linear = |bit: u32| u64::from(filter >> bit & 1);
    let anisotropic = filter & 0x40 != 0;
    let comparison = filter & 0x180 == 0x80;
    // D3D12 address modes (wrap 1, mirror 2, clamp 3, border 4, mirror
    // once 5) as Metal's.
    let address = |m: u32| match m {
        1 => 2,
        2 => 3,
        4 => 5,
        5 => 1,
        _ => 0,
    };
    // Metal's border colours: transparent black 0, opaque black 1, opaque
    // white 2. Depth/shadow samplers often specify (1, 0, 0, 0) for far-plane
    // white in R; map both (1, 1, 1, 1) and (1, 0, 0, 0) to opaque white.
    let (r, g, b, a) = (f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10]));
    let border = if r >= 0.5 && (a >= 0.5 || (g < 0.5 && b < 0.5)) {
        2
    } else if a >= 0.5 {
        1
    } else {
        0
    };
    SamplerArgs {
        min: if anisotropic { 1 } else { linear(4) },
        mag: if anisotropic { 1 } else { linear(2) },
        // Metal: not mipmapped 0, nearest 1, linear 2.
        mip: 1 + linear(0),
        u: address(w[1]),
        v: address(w[2]),
        w: address(w[3]),
        compare: if comparison { crate::pipeline::metal::compare(windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC(w[6] as i32)) } else { 0 },
        anisotropy: if anisotropic { u64::from(w[5].clamp(1, 16)) } else { 1 },
        lod_min: u64::from(w[11]),
        lod_max: u64::from(w[12]),
        border,
        normalized: 1,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An amortized shard is swept again only after
    /// it grows past where its last sweep left it, still drops dead owners
    /// then, and is still cleared past twice the cap.
    #[test]
    fn placed_shard_spaces_sweeps_and_keeps_its_limit() {
        let view = || CachedMetalView {
            generation: 1,
            sampler: false,
            entry: Entry::default(),
            words: [0; 4],
            stride_val: 0,
            null_view: 0,
            level: 0,
            owner: None,
            texture: None,
            depth: None,
        };
        let mut shard = PlacedShard::new();
        for key in 0..=PLACED_CACHE_CAP as u64 {
            shard.entries.insert(key, view());
        }
        shard.trim(true);
        let next = shard.prune_above;
        assert!(next > shard.entries.len());
        // A dead owner stays until the next sweep; a lookup refuses it.
        shard.entries.get_mut(&0).unwrap().owner = Some(Weak::new());
        shard.trim(true);
        assert!(shard.entries.contains_key(&0));
        assert!(resolve_cached_entry(&shard.entries[&0], false, 1).is_none());
        for key in shard.entries.len() as u64..=next as u64 {
            shard.entries.insert(key, view());
        }
        shard.trim(true);
        assert!(!shard.entries.contains_key(&0));
        for key in next as u64 + 1..=2 * PLACED_CACHE_CAP as u64 + 1 {
            shard.entries.insert(key, view());
        }
        shard.trim(true);
        assert!(shard.entries.is_empty());
        assert_eq!(shard.prune_above, PLACED_CACHE_CAP);
        // Not amortized: every trim past the cap sweeps, as before.
        let mut shard = PlacedShard::new();
        for key in 0..=PLACED_CACHE_CAP as u64 {
            shard.entries.insert(key, view());
        }
        shard.trim(false);
        assert_eq!(shard.prune_above, PLACED_CACHE_CAP);
        assert_eq!(shard.entries.len(), PLACED_CACHE_CAP + 1);
    }

    /// A raw or structured view over a range that
    /// only its first page is wrapped for is cut at the end of what is
    /// wrapped, and its slot waits on the rest, else it stays cut when the
    /// rest arrives.
    fn partly_wrapped_view_waits(name: &str, make: fn(u64, &mut SlotMeta) -> Entry) {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = make(at, &mut meta);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        assert_ne!(e.gpu, 0, "the wrapped page is read now");
        assert_eq!(e.metadata, 1 << 16, "cut at the end of the wrapped page");
        assert_eq!(meta.missed_va, at + (1 << 16), "the slot waits on the page that is missing");
    }

    #[test]
    fn a_buffer_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_buffer_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| buffer(at, 2 << 16, meta));
    }

    #[test]
    fn a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| {
            buffer_view(at, 2 << 16, None, false, meta)
        });
    }

    /// A view over three pages with the first two
    /// wrapped is cut by the third: its slot waits on that page, not on the
    /// second, which it has, and the wrap that arrives there has the slot
    /// made again.
    #[test]
    fn a_view_cut_by_a_gap_further_on_waits_on_the_gap() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let name = "a_view_cut_by_a_gap_further_on_waits_on_the_gap";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        crate::metal::memory::wrap(at as usize + (1 << 16), 1 << 16);
        assert_eq!(crate::metal::memory::first_gap(at, 3 << 16), Some(at + (2 << 16)));
        assert_eq!(crate::metal::memory::first_gap(at, 2 << 16), None, "two pages are all wrapped");
        let mut meta = SlotMeta::default();
        let e = buffer(at, 3 << 16, &mut meta);
        assert_ne!(e.gpu, 0, "the wrapped pages are read now");
        assert_eq!(meta.missed_va, at + (2 << 16), "the slot waits on the page no wrap holds");
        note_missed_slot(meta.missed_va >> 16, Arc::as_ptr(&h) as usize, 2);
        h.keys[2].store(9, Ordering::Release);
        crate::metal::memory::wrap(at as usize + (2 << 16), 1 << 16);
        assert_eq!(h.keys[2].load(Ordering::Acquire), FORGOTTEN_KEY, "the gap was wrapped: the slot is made again");
        for page in [2, 1, 0] {
            crate::metal::memory::unwrap(at as usize + (page << 16), 0);
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_METAL_SHADOW_REFRESH=changed`: a shadow's bytes are put in only when they differ, widened RGB32
    /// elements get their fourth word, and a change is reported.
    #[test]
    fn shadow_copy_if_changed_copies_only_changes() {
        let src: Vec<u8> = (0..24u8).collect();
        let mut dst = vec![0u8; 24];
        assert!(copy_if_changed(&src, &mut dst, None));
        assert_eq!(dst, src);
        assert!(!copy_if_changed(&src, &mut dst, None), "the same bytes again are no change");

        let mut wide = vec![0u8; 32];
        assert!(copy_if_changed(&src, &mut wide, Some(1)));
        assert_eq!(&wide[..12], &src[..12]);
        assert_eq!(&wide[12..16], &1u32.to_le_bytes());
        assert_eq!(&wide[16..28], &src[12..24]);
        assert_eq!(&wide[28..32], &1u32.to_le_bytes());
        assert!(!copy_if_changed(&src, &mut wide, Some(1)));
        let mut later = src.clone();
        later[13] = 99;
        assert!(copy_if_changed(&later, &mut wide, Some(1)));
        assert_eq!(wide[17], 99);
    }

    /// `VICTORY_METAL_SHADOW_REFRESH=spans`: shadows are sorted by address; close ones (overlapping, touching or
    /// within `SPAN_GAP`) share a run, far ones and those past `SPAN_MAX` start their own.
    #[test]
    fn plan_spans_joins_close_shadows() {
        let base = 0x1_0000_0000u64;
        let mut items = vec![
            (base + 10_000, 100, 3, ()),
            (base, 64, 1, ()),
            (base + 32, 64, 2, ()),
            (base + 96 + SPAN_GAP, 16, 4, ()),
            (base + (8 << 20), 1300, 5, ()),
            (base + (8 << 20) + 1300, SPAN_MAX as usize, 6, ()),
        ];
        let spans = plan_spans(&mut items);
        assert_eq!(items.iter().map(|i| i.2).collect::<Vec<_>>(), vec![1, 2, 4, 3, 5, 6], "sorted by address");
        assert_eq!(spans[0], (base, 96 + SPAN_GAP as usize + 16, 0..3), "overlapping and within the gap");
        assert_eq!(spans[1], (base + 10_000, 100, 3..4), "past the gap");
        assert_eq!(spans[2], (base + (8 << 20), 1300, 4..5));
        assert_eq!(spans[3], (base + (8 << 20) + 1300, SPAN_MAX as usize, 5..6), "the run would pass SPAN_MAX");
        for (start, len, range) in &spans {
            for i in &items[range.clone()] {
                assert!(i.0 >= *start && i.0 + i.1 as u64 <= start + *len as u64, "each shadow lies in its run");
            }
        }
    }

    /// `VICTORY_METAL_SHADOW_SLABS=1`: two small RGB32 shadows land in one
    /// slab, 256 bytes apart, Metal makes a texture buffer at the second
    /// offset, each holds its texels widened to RGBA32, and their wrap going
    /// returns only the views (the slab is still being filled).
    #[test]
    fn small_shadow_typed_views_pack_into_one_slab() {
        let name = "small_shadow_typed_views_pack_into_one_slab";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: before any shadow asks for the switch in this process.
        unsafe { std::env::set_var("VICTORY_METAL_SHADOW_SLABS", "1") };
        if !slabs_on() {
            println!("SKIPPED {name}: the switch was read before this test set it");
            return;
        }
        const RGBA32_UINT: u64 = 123; // MTLPixelFormatRGBA32Uint
        let wrap_id = u64::MAX - 7;
        let texels = 8u64;
        let a: Vec<u32> = (0..texels as u32 * 3).collect();
        let b: Vec<u32> = (100..100 + texels as u32 * 3).collect();
        let (before, ..) = shadow_typed_live();
        let first = shadow_typed_view(wrap_id, a.as_ptr() as u64, texels * 12, 7, RGBA32_UINT, texels, 16, Some(1)).expect("first shadow");
        let second = shadow_typed_view(wrap_id, b.as_ptr() as u64, texels * 12, 7, RGBA32_UINT, texels, 16, Some(1)).expect("second shadow");
        assert_ne!(first, second);
        assert_eq!(shadow_typed_live().0, before + 2);
        let (slab, live, cpu) = {
            let guard = SLABS.lock().unwrap();
            let s = guard.as_ref().expect("slabs");
            let id = s.current.expect("a slab being filled");
            let sl = &s.all[&id];
            (id, sl.live, sl.cpu)
        };
        assert!(live >= 2, "slab {slab} holds {live} shadows");
        let entries = SHADOW_TYPED.read().unwrap();
        let mine = &entries.as_ref().unwrap()[&wrap_id];
        let offsets: Vec<usize> = [a.as_ptr(), b.as_ptr()]
            .iter()
            .map(|p| match mine[&(*p as u64, texels * 12, 7)].buf {
                ShadowBuf::Slab(id) => {
                    assert_eq!(id, slab);
                    let at = SLABS.lock().unwrap().as_ref().unwrap().all[&id].used;
                    at
                }
                ShadowBuf::Own(_) => panic!("a small shadow got a buffer of its own"),
            })
            .collect();
        drop(entries);
        assert_eq!(offsets[0], offsets[1], "one slab, filled to the same mark");
        let used = offsets[0];
        assert!(used >= 2 * SLAB_ALIGN, "two shadows of 128 bytes take two 256-byte steps, used {used}");
        // The second shadow starts one step after the first.
        // SAFETY: the slab is live and holds both shadows.
        let words = unsafe { std::slice::from_raw_parts((cpu + used - 2 * SLAB_ALIGN) as *const u32, (2 * SLAB_ALIGN) / 4) };
        for (k, src) in [&a, &b].into_iter().enumerate() {
            let base = k * SLAB_ALIGN / 4;
            for t in 0..texels as usize {
                assert_eq!(&words[base + t * 4..base + t * 4 + 3], &src[t * 3..t * 3 + 3], "shadow {k} texel {t}");
                assert_eq!(words[base + t * 4 + 3], 1, "shadow {k} texel {t} w");
            }
        }
        let gone = wrap_gone(wrap_id);
        assert_eq!(gone.len(), 2, "the two views, not the slab still being filled");
        assert_eq!(shadow_typed_live().0, before);
        for h in gone {
            crate::metal::memory::bury(h);
        }
    }

    #[cfg(victory_dxc_metal)]
    const TYPED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-typed.dxil"));

    #[cfg(victory_dxc_metal)]
    #[test]
    fn x8_shader_reads_supply_one_before_component_mapping() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        use windows::core::{Interface, IUnknown};

        let name = "x8_shader_reads_supply_one_before_component_mapping";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let shader = include_bytes!(concat!(env!("OUT_DIR"), "/metal-x8-view.dxil"));
        let container = with_root_signature(shader, &layout.serialize()).unwrap();
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let upload = m.new_buffer(256).expect("source pixels");
        let output = m.new_buffer(32).expect("shader readback");
        let heap = m.new_buffer(256).expect("two heap entries");
        // B,G,R,X in memory. Primary colours make linear/sRGB expectations identical.
        let packed = [255u8, 0, 0, 0, 0, 255, 0, 64];
        // SAFETY: eight initialized bytes from the local array to a 256-byte shared buffer.
        unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), upload.cpu as *mut u8, packed.len()) };
        const ID: u32 = 0x1688;
        const A_B_0_1: u32 = (1 << 12) | 3 | (2 << 3) | (4 << 6) | (5 << 9);
        const ONE_ZERO_A_R: u32 = (1 << 12) | 5 | (4 << 3) | (3 << 6);
        // Zero DXGI requests the resource format. None makes the default SRV.
        let cases = [
            (88, None, ID, true),
            (93, None, ID, true),
            (88, Some(0), A_B_0_1, true),
            (92, Some(88), ONE_ZERO_A_R, true),
            (92, Some(93), A_B_0_1, true),
            (87, None, ID, false),
            (91, Some(91), A_B_0_1, false),
            (90, Some(87), ONE_ZERO_A_R, false),
        ];
        let errors = m.errors();
        for (resource_format, view_format, mapping, x8) in cases {
            let res = crate::resource::test_texture(2, 1, resource_format, 1);
            // SAFETY: the fixture returns an owned IUnknown resource reference.
            let _owner = unsafe { IUnknown::from_raw(res.cast_mut().cast()) };
            let tex = crate::metal::texture::texture(res).expect("backing texture");
            let desc = view_format.map(|f| [f, 4, mapping, 0, 0, 1, 0, 0, 0, 0]);
            let view = texture_entry(res, desc.as_ref(), false, &mut SlotMeta::default()).expect("texture SRV");
            assert_ne!(view.view, 0);
            let raw = Entry { gpu: output.gpu, view: 0, metadata: 32 };
            // SAFETY: the shared heap has room for both entries; previous dispatch has finished.
            unsafe {
                write_entry(heap.cpu as *mut Entry, view);
                write_entry((heap.cpu as *mut Entry).add(1), raw);
                std::ptr::write_bytes(output.cpu as *mut u8, 0xcd, 32);
            }
            let mut stream = crate::metal::Stream::default();
            stream.upload(upload.handle, 0, 256, 256, tex.handle, 0, 0, [0; 3], [2, 1, 1]);
            let args: Vec<u8> = [0u32, 1, 0, 0].into_iter().flat_map(u32::to_le_bytes).collect();
            stream.dispatch(pipeline.handle, pipeline.threads, (heap.handle, 0), &args, [1, 1, 1]);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), errors);
            // SAFETY: both shader threads finished their four-u32 stores to this buffer.
            let got = unsafe { std::slice::from_raw_parts(output.cpu as *const u32, 8) };
            let mut expected = Vec::with_capacity(8);
            for (green, blue, x) in [(0, 255, 0), (255, 0, 64)] {
                let alpha = if x8 && x8_alpha_enabled() { 255 } else { x };
                let pixel = match mapping {
                    ID => [0, green, blue, alpha],
                    A_B_0_1 => [alpha, blue, 0, 255],
                    ONE_ZERO_A_R => [255, 0, alpha, 0],
                    _ => unreachable!(),
                };
                expected.extend(pixel);
            }
            assert_eq!(got, expected.as_slice(), "resource={resource_format} view={view_format:?} map={mapping:#x}");
        }
        for handle in [upload.handle, output.handle, heap.handle, pipeline.handle] {
            m.release(handle);
        }
    }

    /// Typed buffer views as texture buffers (`typed_view`): typed-test.hlsl
    /// reads 16 RGBA8 unorm texels through a typed SRV made from a view
    /// description and writes 3i + 1 through an R32 uint typed UAV, every
    /// value checked.
    #[cfg(victory_dxc_metal)]
    #[test]
    fn typed_buffer_views_read_and_write_in_their_format() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_buffer_views_read_and_write_in_their_format";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(TYPED, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, uav, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [data, uav, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // Title buffers, so naming them leaves no window over memory
            // other tests take after (`pages::name_holding`).
            pages::name_buffer(at, 1 << 16);
        }
        // Texel k (from element 4, so 16 bytes in): bytes (k, 2k, 3k, 255).
        for k in 0..64u64 {
            // SAFETY: inside `data`.
            unsafe { ((data + (4 + k) * 4) as *mut [u8; 4]).write([k as u8, 2 * k as u8, 3 * k as u8, 255]) };
        }
        // An RGBA8_UNORM SRV of 64 elements from element 4; an R32_UINT UAV of 64.
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[4], srv[6]) = (28, 1, 4, 64);
        let mut uav_desc = [0u32; 10];
        (uav_desc[0], uav_desc[1], uav_desc[4]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(data, 1 << 16, Some(&srv), false, &mut SlotMeta::default()),
            buffer_view(uav, 1 << 16, Some(&uav_desc), true, &mut SlotMeta::default()),
            buffer(out, 1 << 16, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "texture buffers made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // SAFETY: the outputs' first words; the GPU is done.
        let (floats, words) = unsafe { (std::slice::from_raw_parts(out as *const f32, 64), std::slice::from_raw_parts(uav as *const u32, 16)) };
        for k in 0..16 {
            let want = [k as f32 / 255.0, 2.0 * k as f32 / 255.0, 3.0 * k as f32 / 255.0, 1.0];
            for (j, w) in want.iter().enumerate() {
                assert!((floats[k * 4 + j] - w).abs() < 1e-3, "texel {k} channel {j}: {} for {w}", floats[k * 4 + j]);
            }
            assert_eq!(words[k], 3 * k as u32 + 1, "element {k} written in its format");
        }
        for at in [data, uav, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, uav, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_placed_buffer_view_is_the_range_of_its_memory() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_placed_buffer_view_is_the_range_of_its_memory: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // A buffer of 64 KiB; a raw SRV of 0x20 elements from element 0x10.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 16;
        let mut desc = [0u32; 16];
        desc[0] = 39;
        desc[1] = 1;
        desc[4] = 0x10;
        desc[6] = 0x20;
        desc[8] = 1;
        desc[10] = at as u32;
        desc[11] = (at >> 32) as u32;
        let e = entry(&View::Placed(false, resource, desc), false, &mut SlotMeta::default());
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        assert_eq!((e.gpu, e.metadata), (base + 0x40, 0x80));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(victory_dxc_metal)]
    const BOUNDS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-bounds.dxil"));

    /// D3D12 reads 0 past a view's end and drops writes there, and titles
    /// count on it; through Metal, where the entry's length is all that
    /// bounds a raw view, such accesses must not fault the GPU either:
    /// bounds-test.hlsl, reading and writing 16 MiB past 256-byte views.
    #[cfg(victory_dxc_metal)]
    #[test]
    fn accesses_past_a_views_end_read_zero_and_do_not_fault() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "accesses_past_a_views_end_read_zero_and_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(BOUNDS, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // As title buffers (see the typed test).
            pages::name_buffer(at, 1 << 16);
        }
        // SAFETY: inside `data`.
        unsafe { std::slice::from_raw_parts_mut(data as *mut u32, 1 << 14) }.fill(0x1234_5678);
        // An R32_UINT typed SRV of 64 elements.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[6]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer(data, 256, &mut SlotMeta::default()),
            buffer_view(data, 256, Some(&typed), false, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[2].view != 0, "a texture buffer: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let past = 16u32 << 20;
        let arguments: Vec<u8> = [1u32, 2, 3, past].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        let errors = m.errors();
        // SAFETY: the output's first words; the GPU is done.
        let got = unsafe { std::slice::from_raw_parts(out as *const u32, 32) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert_eq!(errors, 0, "an access past a view's end faulted the GPU");
        assert!(got.iter().all(|&w| w == 0), "reads past the end give 0: {got:x?}");
    }

    #[test]
    fn null_views_name_a_texture_of_their_type_and_kind() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED null_views_name_a_texture_of_their_type_and_kind: no Metal bridge");
            return;
        }
        // A null 2D R32_UINT SRV, a 3D RGBA16F one, a cube, a 2D array UAV.
        let srv = |dxgi: u32, dimension: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (dxgi, dimension);
            d
        };
        let views = [srv(42, 4), srv(10, 8), srv(28, 9), srv(28, 5)];
        assert_eq!(null_view(Some(&srv(42, 2)), false).view, null_view(Some(&srv(42, 4)), false).view, "a null 1D view is a 2D one");
        let ids: Vec<u64> = views.iter().map(|d| null_view(Some(d), false).view).collect();
        assert!(ids.iter().all(|&id| id != 0), "every null view names a texture: {ids:x?}");
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), ids.len(), "one per type and kind");
        assert_eq!(null_view(Some(&srv(42, 4)), true).view, ids[0], "made once");
        // A null typed buffer view: no range, a texture buffer.
        let b = null_view(Some(&srv(42, 1)), false);
        assert_eq!((b.gpu, b.metadata), (0, 0));
        assert_ne!(b.view, 0);
    }

    #[cfg(victory_dxc_metal)]
    const OOB_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-oob-write.dxil"));

    /// D3D12 drops writes past a view's end; through Metal they must not
    /// fault or hang the GPU either: oob-write-test.hlsl stores 64K
    /// elements past a typed buffer view of 64 and a null 3D texture.
    #[cfg(victory_dxc_metal)]
    #[test]
    fn writes_past_a_views_end_do_not_fault() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "writes_past_a_views_end_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(OOB_WRITE, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // An R32_UINT typed UAV of 64 elements; a null 3D UAV.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[4]) = (42, 1, 64);
        let mut volume = [0u32; 10];
        (volume[0], volume[1]) = (2, 8);
        let entries = [
            Entry::default(),
            buffer_view(data, 256, Some(&typed), true, &mut SlotMeta::default()),
            null_view(Some(&volume), true),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 1 << 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "writes past a view's end faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[cfg(victory_dxc_metal)]
    const KIND: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-kind.dxil"));

    /// The title's shaders read integer-format typed views as floats (a
    /// typed multiply over R16G16B16A16_UINT views hung the GPU in the
    /// world): kind-test.hlsl must run to its end through Metal.
    #[cfg(victory_dxc_metal)]
    #[test]
    fn typed_views_read_in_another_kind_do_not_hang() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_views_read_in_another_kind_do_not_hang";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(KIND, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (a, b, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [a, b, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // R16G16B16A16_UINT UAVs of 64 elements.
        let mut d = [0u32; 10];
        (d[0], d[1], d[4]) = (12, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(a, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer_view(b, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [a, b, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [a, b, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "a typed view read in another kind faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[test]
    fn slots_made_from_a_wrap_are_null_once_it_goes() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED slots_made_from_a_wrap_are_null_once_it_goes: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = buffer(at + 256, 4096, &mut meta);
        assert_ne!(e.gpu, 0, "a buffer entry");
        assert_ne!(meta.wrap_id, 0, "the wrap it came from");
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(e) };
        h.keys[3].store(77, Ordering::Release);
        h.slot_nulls[3].store(5, Ordering::Relaxed);
        h.slot_wraps[3].store(meta.wrap_id, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 3 >> WRAP_CHUNK_SHIFT);
        let before = forgotten();
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(3).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 5, 0), "the slot is null, with its stand-in");
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "marked forgotten and made again when next named");
        assert!(forgotten() > before);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes() {
        // Simulates `Heap::metal()` calling `scan()` on a freshly created twin
        // before moving it into a `OnceLock`.
        if crate::metal::metal().is_none() {
            println!("SKIPPED slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes: no Metal bridge");
            return;
        }
        let cell: std::sync::OnceLock<Arc<MetalHeap>> = std::sync::OnceLock::new();
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let placed = cell.get_or_init(|| {
            let Some(h) = MetalHeap::new(false, 8) else {
                panic!("Metal bridge required");
            };
            let mut meta = SlotMeta::default();
            let e = buffer(at + 128, 1024, &mut meta);
            assert_ne!(e.gpu, 0);
            assert_ne!(meta.wrap_id, 0);
            // SAFETY: inside the entries.
            unsafe { h.entries.add(2).write(e) };
            h.keys[2].store(99, Ordering::Release);
            h.slot_nulls[2].store(7, Ordering::Relaxed);
            h.slot_wraps[2].store(meta.wrap_id, Ordering::Relaxed);
            h.note_use_chunk(meta.wrap_id, 2 >> WRAP_CHUNK_SHIFT);
            h
        });
        let before = unsafe { placed.entries.add(2).read() };
        assert_ne!(before.gpu, 0, "live entry found before unwrap");
        crate::metal::memory::unwrap(at as usize, 0);
        let after = unsafe { placed.entries.add(2).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 7, 0), "slot forgotten after moving twin");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn unwritten_slots_name_a_null_texture_or_sampler_not_id_0() {
        let Some(views) = MetalHeap::new(false, 16) else {
            println!("SKIPPED unwritten_slots_name_a_null_texture_or_sampler_not_id_0: no Metal bridge");
            return;
        };
        let samplers = MetalHeap::new(true, 16).expect("a sampler heap twin");
        // A title slot never written, and an index past the title's slots.
        for i in [3usize, 100_000] {
            // SAFETY: inside the entries.
            let (v, s) = unsafe { (views.entries.add(i).read(), samplers.entries.add(i.min(1000)).read()) };
            assert_ne!(v.view, 0, "view slot {i}: a null texture");
            assert_ne!(s.gpu, 0, "sampler slot {i}: a sampler");
        }
    }

    #[test]
    fn a_view_heap_twin_covers_every_index_shaders_may_take() {
        use victory_shader::emit::{HEAP_SAMPLERS, HEAP_VIEWS, NULL_BUFFER_VIEW};
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_view_heap_twin_covers_every_index_shaders_may_take: no Metal bridge");
            return;
        };
        assert!(h.bytes >= HEAP_VIEWS as usize * size_of::<Entry>(), "{} bytes", h.bytes);
        let strides = h.strides.as_ref().expect("the view-stride table");
        // SAFETY: inside the table, a dword per entry.
        let stride = |i: usize| unsafe { strides.at.cast::<u32>().add(i).read() };
        assert_eq!(stride(0), 0, "an empty title slot");
        assert_eq!(stride(8), 4, "the first pair: a raw view");
        assert_eq!(stride(NULL_BUFFER_VIEW as usize), 0);
        for i in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW] {
            // SAFETY: inside the entries.
            let e = unsafe { h.entries.add(i as usize).read() };
            assert_eq!((e.gpu, e.metadata), (0, 0), "the null raw views");
            assert_ne!(e.view, 0, "a stand-in texture buffer for typed accesses");
        }
        let samplers = MetalHeap::new(true, 4).expect("a sampler heap twin");
        assert!(samplers.bytes >= HEAP_SAMPLERS as usize * size_of::<Entry>());
    }

    #[test]
    fn buffer_views_take_their_ranges_from_their_descriptions() {
        // A raw SRV: R32_TYPELESS, buffer, mapping, pad, first 16, 64 elements, stride 0, flags RAW.
        let raw = [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0];
        assert_eq!(buffer_range(&raw, false, 4096), (64, 256));
        // A structured UAV: unknown format, buffer, first 2, 10 elements of 48 bytes.
        let structured = [0, 1, 2, 0, 10, 48, 0, 0, 0, 0];
        assert_eq!(buffer_range(&structured, true, 4096), (96, 480));
        // A typed SRV of RGBA32F: 16 bytes an element; clipped to the buffer.
        let typed = [2, 1, 0x1688, 0, 4, 0, 1000, 0, 0, 0];
        assert_eq!(buffer_range(&typed, false, 1024), (64, 960));
        let overflowing = [39, 1, 0x1688, 0, 0, 1 << 30, 64, 0, 1, 0];
        assert_eq!(buffer_range(&overflowing, false, 4096), (4096, 0));
    }

    #[test]
    fn an_empty_buffer_view_does_not_bind_an_address() {
        let Some(_) = crate::metal::metal() else {
            println!("SKIPPED an_empty_buffer_view_does_not_bind_an_address: no Metal bridge");
            return;
        };
        let storage = Ours::new(1 << 16).expect("storage");
        let address = storage.at as u64;
        crate::metal::memory::wrap(address as usize, 1 << 16);
        let mut raw = [39, 1, 0x1688, 0, 0, 0, 1, 0, 1, 0];
        let regular = buffer_view(address, 1 << 16, Some(&raw), false, &mut SlotMeta::default());
        raw[6] = 0;
        let mut meta = SlotMeta::default();
        let empty = buffer_view(address, 1 << 16, Some(&raw), false, &mut meta);
        crate::metal::memory::unwrap(address as usize, 0);
        assert_ne!(regular.gpu, 0);
        assert_eq!(regular.metadata, 4);
        assert_eq!((empty.gpu, empty.metadata, meta.wrap_id), (0, 0, 0));
        assert_eq!(empty.view, regular.view);
    }

    #[test]
    fn d3d12_samplers_become_metal_samplers() {
        // Linear everything, wrap, LOD 0..13.
        let s = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 13.0f32.to_bits()]);
        assert_eq!((s.min, s.mag, s.mip, s.u), (1, 1, 2, 2));
        // Point, clamp; comparison less-equal; opaque white border.
        let c = sampler_args(&[0x80, 3, 4, 3, 0, 1, 4, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0]);
        assert_eq!((c.min, c.mag, c.mip, c.u, c.v, c.compare, c.border), (0, 0, 1, 0, 5, 3, 2));
        // Anisotropic.
        let a = sampler_args(&[0x55, 1, 1, 1, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((a.min, a.mag, a.anisotropy), (1, 1, 8));
    }
    #[test]
    fn late_entries_are_written_by_the_gpu_and_hold_later_ones_back() {
        let name = "late_entries_are_written_by_the_gpu_and_hold_later_ones_back";
        let (Some(m), Some(h)) = (crate::metal::metal(), MetalHeap::new(false, 8)) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let entry = |v: u64| Entry { gpu: v, view: v + 1, metadata: v + 2 };
        // SAFETY: inside the entries.
        let read = |i: usize| unsafe { h.entries.add(i).read() };
        let late = || h.late_bits[0].load(Ordering::Acquire) & (1 << 5) != 0;
        h.set(5, entry(10), false, None);
        assert_eq!(read(5), entry(10), "written at once");
        h.set(5, entry(20), true, None);
        assert_eq!(read(5), entry(10), "work submitted before reads the old entry");
        h.set(5, entry(30), false, None);
        assert_eq!(read(5), entry(10), "a later entry waits behind the late one");
        h.set(6, entry(40), false, None);
        assert_eq!(read(6), entry(40), "other slots are written at once");
        let mut stream = crate::metal::Stream::default();
        if let Some(staging) = take_late(&mut stream) {
            let serial = m.submit(&mut stream).expect("submitted");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            drop(staging);
        }
        // Another test's submission may have taken them: it writes them too.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while (read(5) != entry(30) || late()) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(read(5), entry(30), "the GPU wrote the slot's last entry");
        assert!(!late(), "and the slot takes entries at once again");
        h.set(5, entry(50), false, None);
        assert_eq!(read(5), entry(50));
    }

    #[test]
    fn a_heap_that_goes_drops_its_late_entries() {
        let name = "a_heap_that_goes_drops_its_late_entries";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let at = Arc::as_ptr(&h) as usize;
        h.set(2, Entry::default(), true, None);
        drop(h);
        let late = LATE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!late.iter().any(|e| e.0 == at), "no entry is left for a heap made at its address");
    }
}
