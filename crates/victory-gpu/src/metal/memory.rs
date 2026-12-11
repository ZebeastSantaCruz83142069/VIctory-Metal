//! mac: title memory as Metal buffers, with no copy (`VICTORY_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use super::Handle;

mod release_timing;

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
    /// mac (`VICTORY_METAL_LAZY_RESIDENCY`): true while this wrap's buffer
    /// is not resident: a step of a large commit that nothing has used yet.
    pub(crate) lazy: AtomicBool,
}

impl Wrap {
    /// This wrap is handed to GPU work: it counts as touched, and a buffer
    /// that was left out of the residency set is resident when this
    /// returns.
    fn used(&self) {
        if !self.touched.load(Ordering::Relaxed) {
            self.touched.store(true, Ordering::Release);
        }
        if self.lazy.load(Ordering::Acquire) && !self.owned {
            // A view of a physical section made without residency
            // (`VICTORY_METAL_ALIAS_LAZY`): the section's buffer is
            // resident when this returns, whichever of its views came
            // first.
            section_pages_used(self.handle, self.gpu, self.len);
            resident_now(self.handle, 0);
            self.lazy.store(false, Ordering::Release);
        } else if self.lazy.load(Ordering::Acquire) {
            // Resident first, then no longer lazy: a second thread that
            // finds the flag still set makes the same call and is back
            // only when the buffer is resident too.
            if let Some(m) = super::metal() {
                m.make_resident(self.handle);
            }
            if self.lazy.swap(false, Ordering::AcqRel) {
                LAZY[1].fetch_add(1, Ordering::Relaxed);
                LAZY[2].fetch_add(self.len as u64, Ordering::Relaxed);
            }
        }
    }
}

/// mac: `VICTORY_METAL_LAZY_RESIDENCY=1` (off unless set): a commit of the
/// title's of [`LAZY_MIN`] bytes or more is wrapped as steps of [`LAZY_STEP`]
/// bytes, each a buffer of its own that is not resident until something
/// hands it to GPU work: a lookup here ([`Wrap::used`]) or a page of it
/// named in the page tables (`super::pages`), the only ways a shader
/// reaches title memory. A page the title committed and never wrote is not
/// wired then, so it does not exist. Late in the scripted scene 1.65 of the
/// 2.97 GiB of such commits had never been written
/// (`VICTORY_METAL_ZERO_SCAN`).
pub(crate) fn lazy_residency() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_LAZY_RESIDENCY").is_ok_and(|v| v != "0"))
}

/// mac (`VICTORY_METAL_ALIAS_LAZY`): the buffers of physical sections made
/// without residency (`crate::alias::MetalPhysicalHeap::new_lazy`), each
/// with its bytes and whether it has been made resident since.
static LAZY_SECTIONS: RwLock<BTreeMap<Handle, (usize, bool)>> = RwLock::new(BTreeMap::new());

/// `handle` is the buffer of a physical section of `len` bytes made without
/// residency: a view of it is wrapped as not resident ([`wrap_slice`]).
pub(crate) fn section_lazy(handle: Handle, len: usize) {
    LAZY_SECTIONS.write().unwrap_or_else(|e| e.into_inner()).insert(handle, (len, false));
}

/// The section whose buffer is `handle` is gone.
pub(crate) fn section_gone(handle: Handle) {
    if !LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
        LAZY_SECTIONS.write().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    }
}

/// Whether `handle` is a section's buffer that is not resident yet.
fn section_waits(handle: Handle) -> bool {
    LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner()).get(&handle).is_some_and(|s| !s.1)
}

/// A buffer left out of the residency set is handed to GPU work, or a page
/// of it is named in the page tables: resident when this returns. For a
/// section's buffer the bridge is asked once, not once for each of its
/// views; a second thread that finds it still waiting makes the same call
/// and is back only when the buffer is resident too.
///
/// `why`, counted for a section: 0 a lookup handed a view of it to GPU work,
/// 1 a page of it was named in the page tables.
pub(crate) fn resident_now(handle: Handle, why: usize) {
    let known = LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner()).get(&handle).map(|s| s.1);
    if known == Some(true) {
        return;
    }
    if let Some(m) = super::metal() {
        m.make_resident(handle);
    }
    if known == Some(false)
        && let Some(s) = LAZY_SECTIONS.write().unwrap_or_else(|e| e.into_inner()).get_mut(&handle)
        && !s.1
    {
        s.1 = true;
        SECTION_WHY[why.min(1)].fetch_add(1, Ordering::Relaxed);
    }
}

/// The 64 KiB pages of sections made without residency that a view handed
/// to GPU work or named in the page tables has shown (by GPU address): what
/// sections of one page each would have had resident.
static SECTION_PAGES: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

/// A view of `len` bytes at GPU address `gpu` of the section whose buffer is
/// `handle` is used for the first time: its pages are counted.
pub(crate) fn section_pages_used(handle: Handle, gpu: u64, len: usize) {
    if !LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner()).contains_key(&handle) {
        return;
    }
    let mut pages = SECTION_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    for page in (gpu >> 16)..(gpu + len as u64).div_ceil(1 << 16) {
        pages.insert(page);
    }
}

/// Sections made resident by a lookup and by a page named ([`resident_now`]).
static SECTION_WHY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the alias pool's line: the sections made resident by a lookup and
/// by a page named in the page tables; then, of the views mapped now onto
/// sections made without residency, their bytes and the bytes of those a
/// lookup has handed to GPU work; then the bytes of the distinct pages used
/// ([`SECTION_PAGES`]).
pub(crate) fn lazy_section_use() -> [u64; 5] {
    let sections = LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner());
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (mut mapped, mut touched) = (0u64, 0u64);
    for w in map.values().filter(|w| !w.owned && sections.contains_key(&w.handle)) {
        mapped += w.len as u64;
        if w.touched.load(Ordering::Relaxed) {
            touched += w.len as u64;
        }
    }
    let pages = SECTION_PAGES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    [SECTION_WHY[0].load(Ordering::Relaxed), SECTION_WHY[1].load(Ordering::Relaxed), mapped, touched, pages << 16]
}

/// (sections made without residency now, their bytes, those made resident
/// since, their bytes), for the alias pool's line (`super::poolheap`).
pub(crate) fn lazy_sections() -> [u64; 4] {
    let map = LAZY_SECTIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut n = [0u64; 4];
    for &(len, resident) in map.values() {
        n[0] += 1;
        n[1] += len as u64;
        if resident {
            n[2] += 1;
            n[3] += len as u64;
        }
    }
    n
}

const LAZY_STEP: usize = 32 << 20;
const LAZY_MIN: usize = 64 << 20;
/// Steps wrapped without residency (count), those made resident since
/// (count, bytes), and the bytes of all steps.
static LAZY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The commits wrapped as steps: their start and whole length, for the
/// release that names only the start.
static SPLIT: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// (steps wrapped without residency, steps made resident since, their
/// bytes, the bytes of all steps), for the frame summary's line.
pub(crate) fn lazy_counts() -> [u64; 4] {
    std::array::from_fn(|i| LAZY[i].load(Ordering::Relaxed))
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Wraps by their start.
static WRAPS: RwLock<BTreeMap<usize, Wrap>> = RwLock::new(BTreeMap::new());
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced, or a new
/// wrap lands immediately adjacent to a touched wrap (so an existing segment's
/// resolved addresses or root-view spans could change).
static MOVE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Epoch bumped only when an active mapping/span could change out from under a
/// recorded segment (letting `queue::pump` skip `stream.resolved` otherwise).
pub(crate) fn move_epoch() -> u64 {
    MOVE_EPOCH.load(Ordering::Acquire)
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

fn find(map: &BTreeMap<usize, Wrap>, va: usize) -> Option<Place> {
    let (&start, w) = map.range(..=va).next_back()?;
    let offset = va - start;
    (offset < w.len).then(|| {
        w.used();
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    })
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
#[track_caller]
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
#[track_caller]
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
#[track_caller]
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 16 << 20;
    const MAX_BUF: u64 = 32 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) if len <= MAX_BUF => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(CHUNK - 1)).max(start);
            let hi = lo.saturating_add(2 * CHUNK).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    let va_u = va as usize;
    // mac (`VICTORY_PAGER_ARENA`): in the pager's arena the window ends with the step `va` lies in, where no
    // hand-out runs from one step into the next: each step is a buffer of its own, and a window over two is a
    // third buffer of 64 MiB over both.
    let (lo_limit, hi_limit) = crate::pager::within_step(va_u, lo_limit, hi_limit);
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&first, w) = match map.range(..=va_u).next_back() {
        Some((s, w)) if va_u - *s < w.len => (s, w),
        _ => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            return None;
        }
    };
    let first_end = first + w.len;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let found = if first_end >= hi_limit || !map.contains_key(&first_end) {
        find(&map, va_u)
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || !map.contains_key(&(s + l)))
                })
                .map(|(&(s, _), w)| {
                    let offset = va_u - s;
                    Place {
                        handle: w.handle,
                        offset: (w.base_offset + offset) as u64,
                        wrap_offset: offset as u64,
                        gpu: w.gpu + offset as u64,
                        left: w.len - offset,
                        id: w.id,
                        wrap_id: w.wrap_id,
                    }
                })
        };
        if let Some(p) = fast_span {
            Some(p)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get(&run_end) else { break };
                run_end += next.len;
            }
            span_for_root_view(&map, va_u, first, run_end, lo_limit).or_else(|| find(&map, va_u))
        }
    };
    if let Some(p) = found {
        collect(p.handle);
        if super::fault_scan::on() {
            super::fault_scan::note(std::panic::Location::caller(), va, 0, &p, super::fault_scan::Kind::RootPair);
        }
    }
    found
}

/// `VICTORY_METAL_FAULT_SCAN`: the wrap holding title address `va` (start, length, the GPU address of `va`), with no
/// side effects.
pub(crate) fn peek(va: u64) -> Option<(u64, u64, u64)> {
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&start, w) = map.range(..=va as usize).next_back()?;
    let offset = va as usize - start;
    (offset < w.len).then(|| (start as u64, w.len as u64, w.gpu + offset as u64))
}

/// `VICTORY_METAL_FAULT_SCAN`: the wraps and spans whose GPU range holds `addr`, else the nearest below and above
/// it, each with the title address `addr` would stand for in it and what holds that address now.
pub(crate) fn fault_lines(addr: u64, out: &mut Vec<String>) {
    /// (title address, length, GPU address, handle, base offset, owned, pair id)
    type Item = (usize, usize, u64, Handle, usize, bool, Option<u32>);
    fn scan(what: &str, items: impl Iterator<Item = Item>, addr: u64, out: &mut Vec<String>) {
        let (mut inside, mut below, mut above): (Vec<Item>, Option<(u64, Item)>, Option<(u64, Item)>) = (Vec::new(), None, None);
        let mut n = 0usize;
        for it in items {
            n += 1;
            let (_, len, gpu, ..) = it;
            let end = gpu + len as u64;
            if addr >= gpu && addr < end {
                inside.push(it);
            } else if end <= addr {
                let d = addr - end;
                if below.is_none_or(|(bd, _)| d < bd) {
                    below = Some((d, it));
                }
            } else {
                let d = gpu - addr;
                if above.is_none_or(|(ad, _)| d < ad) {
                    above = Some((d, it));
                }
            }
        }
        let describe = |how: String, (va, len, gpu, handle, base, owned, id): Item| {
            let meant = (va as u64).wrapping_add(addr.wrapping_sub(gpu));
            let now = peek(meant)
                .map_or_else(|| "no wrap holds it now".to_string(), |(s, l, g)| format!("wrap {s:#x}+{l:#x} holds it now at GPU {g:#x}"));
            format!(
                "{what} {how}: title {va:#x}+{len:#x} at GPU {gpu:#x} (handle {handle:#x}, base {base:#x}, owned {owned}, pair {id:?}); the address stands for title {meant:#x}: {now}"
            )
        };
        out.push(format!("{what}s: {n}, {} hold the address", inside.len()));
        for it in inside.into_iter().take(8) {
            out.push(describe("HOLDS it".into(), it));
        }
        if let Some((d, it)) = below {
            out.push(describe(format!("nearest below ({d:#x} past its end)"), it));
        }
        if let Some((d, it)) = above {
            out.push(describe(format!("nearest above ({d:#x} before its start)"), it));
        }
    }
    // Copied out first: `scan` takes `WRAPS` again (`peek`), and `remove_in` takes `SPANS` under `WRAPS`.
    let wraps: Vec<Item> = {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        map.iter().map(|(&s, w)| (s, w.len, w.gpu, w.handle, w.base_offset, w.owned, w.id)).collect()
    };
    scan("wrap", wraps.into_iter(), addr, out);
    let spans: Vec<Item> = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        spans.iter().map(|(&(s, _), w)| (s, w.len, w.gpu, w.handle, w.base_offset, w.owned, w.id)).collect()
    };
    scan("span", spans.into_iter(), addr, out);
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. Under `WRAPS`' read lock (`map`).
fn span_for_root_view(map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize) -> Option<Place> {
    let place_of = |start: usize, w: &Wrap| {
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let first_wrap = map.get(&run_start)?;
    first_wrap.used();
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        next.used();
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let (mut wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                lazy: AtomicBool::new(false),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        // mac (`VICTORY_PAGER_ARENA`): a span over steps, said (the first of them).
        crate::pager::span_made(va, cur - va, run_start, run_len);
        note_span_made(run_signature(map, run_start, cur), run_len);
        let made = wrap_writable(m, run_start, run_len, false)?;
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                lazy: AtomicBool::new(false),
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        m.release(handle);
    }
    existing
}

/// mac, diagnostics (`VICTORY_METAL_HITCH_MS`): the physical pages a run of
/// wraps `[start, end)` shows, as a number: the sequence of each wrap's
/// buffer, offset in it and length. Two runs with the same number show the
/// same pages in the same order, wherever they are mapped.
fn run_signature(map: &BTreeMap<usize, Wrap>, start: usize, end: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (_, w) in map.range(start..end) {
        for word in [w.handle, w.base_offset as u64, w.len as u64] {
            h = (h ^ word).wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        }
    }
    h
}

/// mac, diagnostics: spans made as buffers of their own, by whether a span
/// over the same physical pages ([`run_signature`]) was made before in this
/// run: never; within 8 frames; within 120; longer ago. Calls and bytes,
/// since the last [`take_span_counts`]. Sizes how much a store of spans kept
/// by their pages would save: each one made is an allocation the residency
/// set takes in, and each one let go one it gives up.
static SPAN_SEEN: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
static SPANS_MADE: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

fn note_span_made(signature: u64, len: usize) {
    let frame = crate::frame::current();
    let mut seen = SPAN_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let before = seen.get_or_insert_with(Default::default).insert(signature, frame);
    let kind = match before.map(|at| frame.saturating_sub(at)) {
        None => 0,
        Some(0..=8) => 1,
        Some(9..=120) => 2,
        Some(_) => 3,
    };
    SPANS_MADE[kind][0].fetch_add(1, Ordering::Relaxed);
    SPANS_MADE[kind][1].fetch_add(len as u64, Ordering::Relaxed);
}

/// [`SPANS_MADE`], taken: `(calls, bytes)` for spans over pages never spanned
/// before, spanned within 8 frames, within 120, and longer ago.
pub(crate) fn take_span_counts() -> [(u64, u64); 4] {
    std::array::from_fn(|i| (SPANS_MADE[i][0].swap(0, Ordering::Relaxed), SPANS_MADE[i][1].swap(0, Ordering::Relaxed)))
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
}

struct WrapCache {
    active: u32,
    next: usize,
    entries: [CachedWrap; 8],
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            next: 0,
            entries: [CachedWrap {
                start: 0,
                end: 0,
                base_offset: 0,
                base_gpu: 0,
                handle: 0,
                id: None,
                wrap_id: 0,
            }; 8],
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// `VICTORY_METAL_PUMP_WRAP_CACHE=1` (off unless
/// set). A pump looks every address of a batch's commands up in the wraps,
/// each lookup taking the wraps' lock; with the switch it keeps
/// the thread's cache of the last wraps found ([`WrapCacheGuard`]) for the
/// batch, as the heap slots' sync does, under the `BUILDING` it reads anyway.
pub(crate) fn pump_wrap_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_PUMP_WRAP_CACHE");
        if on {
            tracing::info!("VICTORY_METAL_PUMP_WRAP_CACHE=1: a batch of submissions resolves its addresses with the thread's wrap cache");
        }
        on
    })
}

/// Scoped guard activating the thread-local 8-entry wrap translation cache.
/// Caller MUST hold `BUILDING.read()` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read()`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                c.next = 0;
                for e in &mut c.entries {
                    e.end = 0;
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
            if c.active == 0 {
                for e in &mut c.entries {
                    e.end = 0;
                }
            }
        });
    }
}

/// The first address in `[va, va + len)` no wrap
/// holds, found by walking from the wrap holding `va` to the wrap that
/// starts where it ends, and so on; `None` where wraps hold all of it.
/// Where a view of the range is cut short, this is the page a wrap must
/// arrive on for the view to be made whole.
pub(crate) fn first_gap(va: u64, len: u64) -> Option<u64> {
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let end = va.saturating_add(len);
    let mut at = va;
    while at < end {
        match map.range(..=at as usize).next_back() {
            Some((&start, w)) if (at as usize) - start < w.len => at = (start + w.len) as u64,
            _ => return Some(at),
        }
    }
    None
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
#[track_caller]
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `move_epoch` is unchanged) rather than a multi-wrap span.
#[track_caller]
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        MISSES.fetch_add(1, Ordering::Relaxed);
        note_miss();
        if sites::on() {
            sites::note(sites::NULL, std::panic::Location::caller(), va, len, 0, None);
        }
        return None;
    }
    if let Some(hit) = WRAP_CACHE.with(|c| {
        let c = c.borrow();
        if c.active == 0 {
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        for e in &c.entries {
            if e.end != 0 && va >= e.start && end_need <= e.end {
                let d = va - e.start;
                return Some(Place {
                    handle: e.handle,
                    offset: e.base_offset + d,
                    wrap_offset: d,
                    gpu: e.base_gpu + d,
                    left: (e.end - va) as usize,
                    id: e.id,
                    wrap_id: e.wrap_id,
                });
            }
        }
        None
    }) {
        collect(hit.handle);
        return Some((hit, true));
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let place = find(&map, va as usize);
    let mut is_single = true;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            Some(span) => {
                is_single = false;
                Some(span)
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                if sites::on() {
                    sites::note(sites::CROSSING, std::panic::Location::caller(), va, len, p.left as u64, Some(&*map));
                }
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            if sites::on() {
                sites::note(sites::MISS, std::panic::Location::caller(), va, len, 0, Some(&*map));
            }
            None
        }
        other => other,
    };
    if let Some(p) = found {
        collect(p.handle);
        if super::fault_scan::on() {
            let kind = if is_single { super::fault_scan::Kind::Wrap } else { super::fault_scan::Kind::Span };
            super::fault_scan::note(std::panic::Location::caller(), va, len, &p, kind);
        }
        if is_single && (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let idx = c.next;
                    c.entries[idx] = CachedWrap {
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                    };
                    c.next = (idx + 1) & 7;
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> Option<Place> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    w.used();
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                next.used();
                if next.handle != first_handle || next.base_offset != next_base {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return None,
        }
    }
    let run_len = run_end - first;
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let (wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                lazy: AtomicBool::new(false),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        // mac (`VICTORY_PAGER_ARENA`): a span over steps of the pager's arena, said (the first of them).
        crate::pager::span_made(va, len, first, run_len);
        note_span_made(run_signature(map, first, run_end), run_len);
        let made = wrap_writable(m, first, run_len, false)?;
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                lazy: AtomicBool::new(false),
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(first, run_len)) {
            let offset = va - first;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((first, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - first;
    Some(Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    })
}

/// `VICTORY_METAL_WRAP_FAST=1` (off unless set). A
/// wrap that overlaps none there is releases and changes no wrap, so it does
/// not need [`BUILDING`] for writing: it is added under the wraps' own lock.
/// Every wrap took `BUILDING` for writing, and every heap slot built on a
/// recording thread takes it for reading: while the world streams in (300
/// wraps a second) each recording thread stood 7 ms of a 49 ms frame waiting
/// to read it in `MetalHeap::sync_changed`, a third of the time it had work.
/// A slot that looked for the wrap just before it was added and missed is
/// made again by `wraps_arrived`, or by its own look at the wraps' epoch
/// after it noted the miss.
fn wrap_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_WRAP_FAST");
        if on {
            tracing::info!("VICTORY_METAL_WRAP_FAST=1: a wrap that overlaps no other is added without the slot builders' lock");
        }
        on
    })
}

/// Whether a wrap of `map` holds a byte of `[at, at + len)`.
fn has_overlap(map: &BTreeMap<usize, Wrap>, at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    map.range(at..end).next().is_some() || map.range(..at).next_back().is_some_and(|(&start, w)| start + w.len > at)
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    let mut fast = wrap_fast();
    loop {
        // mac: without the slot builders' lock while the range overlaps no wrap ([`wrap_fast`]).
        let _building = (!fast).then(|| BUILDING.write().unwrap_or_else(|e| e.into_inner()));
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        if fast && has_overlap(&map, at, len) {
            // Wraps to release: with the lock, from the start.
            fast = false;
            continue;
        }
        let removed = if fast { Removed::default() } else { remove_in(&mut map, at, len) };
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        // mac (`VICTORY_METAL_ALIAS_LAZY`): a view of a section whose buffer is not resident yet.
        let lazy = section_waits(handle);
        let id = super::pages::added(at as u64, len as u64, gpu, lazy.then_some(handle));
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(false),
                lazy: AtomicBool::new(lazy),
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
        }
        WRAPS_MADE[4][0].fetch_add(1, Ordering::Relaxed);
        WRAPS_MADE[4][1].fetch_add(len as u64, Ordering::Relaxed);
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// mac, diagnostics: wraps made that are buffers of their own (each one an
/// allocation added to the residency set), by who asked: the title's commits
/// (`crate::title_memory_committed`), mapped views of physical pages that
/// are not slices of a Metal-backed section (`crate::physical_runs::mapped`),
/// the lists' own memory, others; calls and bytes, since the last
/// [`take_wrap_counts`]. And the mapped views that are slices (no allocation).
static WRAPS_MADE: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];

/// [`WRAPS_MADE`], taken: `(calls, bytes)` for commits, mapped views, lists,
/// others and slices.
pub(crate) fn take_wrap_counts() -> [(u64, u64); 5] {
    std::array::from_fn(|i| (WRAPS_MADE[i][0].swap(0, Ordering::Relaxed), WRAPS_MADE[i][1].swap(0, Ordering::Relaxed)))
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
#[track_caller]
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    let asked = std::panic::Location::caller().file();
    let who = if asked.ends_with("lib.rs") {
        0
    } else if asked.ends_with("physical_runs.rs") {
        1
    } else if asked.contains("list") {
        2
    } else {
        3
    };
    // mac: a large commit of the title's as steps that are resident once
    // used (`lazy_residency`).
    if who == 0 && len >= LAZY_MIN && lazy_residency() {
        SPLIT.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
        for from in (at..at + len).step_by(LAZY_STEP) {
            wrap_range(m, from, (at + len - from).min(LAZY_STEP), who, true);
        }
        return;
    }
    wrap_range(m, at, len, who, false);
}

/// mac (`VICTORY_PAGER_ARENA`, `crate::pager`): a step of the pager's arena,
/// committed just now, wrapped; with `lazy` as a step of a large commit is:
/// not resident until used, where `VICTORY_METAL_LAZY_RESIDENCY` is on.
pub(crate) fn wrap_step(at: usize, len: usize, lazy: bool) {
    let Some(m) = super::metal() else { return };
    wrap_range(m, at, len, 0, lazy && lazy_residency());
}

/// mac (`crate::pager`): whether the wrap that starts at `at` is one, and
/// its buffer still not resident (nothing has handed it to GPU work).
pub(crate) fn step_waits(at: usize) -> bool {
    WRAPS.read().unwrap_or_else(|e| e.into_inner()).get(&at).is_some_and(|w| w.lazy.load(Ordering::Acquire))
}

/// [`wrap`]'s one range; `lazy`: its buffer is not resident until used.
fn wrap_range(m: &super::Metal, at: usize, len: usize, who: usize, lazy: bool) {
    let mut fast = wrap_fast();
    loop {
        // mac: without the slot builders' lock while the range overlaps no wrap ([`wrap_fast`]).
        let _building = (!fast).then(|| BUILDING.write().unwrap_or_else(|e| e.into_inner()));
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        if fast && has_overlap(&map, at, len) {
            // Wraps to release: with the lock, from the start.
            fast = false;
            continue;
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = if fast { Removed::default() } else { remove_in(&mut map, at, len) };
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let wrapped = match wrap_writable(m, at, len, lazy) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                if lazy {
                    LAZY[0].fetch_add(1, Ordering::Relaxed);
                    LAZY[3].fetch_add(len as u64, Ordering::Relaxed);
                }
                let id = super::pages::added(at as u64, len as u64, w.gpu, lazy.then_some(w.handle));
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id,
                        wrap_id: next_wrap_id(),
                        owned: true,
                        touched: AtomicBool::new(false),
                        lazy: AtomicBool::new(lazy),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
                }
                WRAPS_MADE[who][0].fetch_add(1, Ordering::Relaxed);
                WRAPS_MADE[who][1].fetch_add(len as u64, Ordering::Relaxed);
                true
            }
            None => {
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                false
            }
        };
        drop(map);
        drop(_building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
fn wrap_writable(m: &super::Metal, at: usize, len: usize, lazy: bool) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = if lazy { m.wrap_deferred(at as *const u8, len) } else { m.wrap(at as *const u8, len) };
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
#[derive(Default)]
struct PinState {
    counts: std::collections::HashMap<super::Handle, u32>,
    buried: std::collections::HashSet<super::Handle>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: std::collections::HashSet<super::Handle>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
}

impl Pins {
    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        to_grave.push(h);
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn collect(handle: super::Handle) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut()
            && pins.handles.insert(handle)
        {
            let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
            let state = state.get_or_insert_with(PinState::default);
            *state.counts.entry(handle).or_default() += 1;
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// The newest frame all of whose submitted work the GPU has run, as [`reap`]
/// last found it (0 before any has).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// The newest frame all of whose submitted work the GPU has run: what was
/// submitted in it or before it (an upload, say) has been done, and any list
/// that has not run yet was submitted after it.
pub(crate) fn finished_frame() -> u64 {
    FINISHED.load(Ordering::Relaxed)
}

/// Once a frame: releases what went [`GRAVE_FRAMES`] frames or more before
/// a frame whose submitted work the GPU has run (it runs frames behind:
/// waiting for all of it to be done, the grave never emptied).
pub(crate) fn reap(frame: u64, last_serial: u64) {
    // mac (`VICTORY_METAL_GOVERNOR`): the device's memory, looked at once a frame; past its target the pass runs
    // without waiting for its turn.
    let for_target = super::governor::look(frame);
    if (frame.is_multiple_of(15) || for_target) && frame > 0 {
        super::texture::evict_unused(frame);
    }
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    drain_deferred_ids();
    // The newest present whose work has all run.
    let mut finished = None;
    {
        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        presents.push_back((frame, last_serial));
        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
            finished = presents.pop_front().map(|(f, _)| f);
        }
    }
    let Some(finished) = finished else { return };
    FINISHED.store(finished, Ordering::Relaxed);
    let mut popped = Vec::new();
    {
        let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
        while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
            if let Some((_, item)) = grave.pop_front() {
                popped.push(item);
            }
        }
    }
    if popped.is_empty() {
        return;
    }
    let timing = release_timing::start();
    let popped_count = popped.len();
    let mut objects = Vec::new();
    let mut memories = Vec::new();
    for item in popped {
        match item {
            Gone::Object(h) => objects.push(h),
            Gone::Memory(at) => memories.push(at),
        }
    }
    // Never release a handle that is still pinned; move it to `buried` so
    // it returns to the grave once its last pin drops.
    if !objects.is_empty() {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        objects.retain(|&h| {
            if state.counts.contains_key(&h) {
                state.buried.insert(h);
                false
            } else {
                true
            }
        });
    }
    let handles = objects.len();
    let mappings = memories.len();
    let handles_start_us = timing.as_ref().map_or(0, |_| release_timing::now_us());
    for handle in objects {
        m.release(handle);
    }
    let handles_done_us = timing.as_ref().map_or(0, |_| release_timing::now_us());
    for at in memories {
        // SAFETY: memory of ours, no longer read.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(at as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
    if let Some(timing) = timing {
        timing.finish(release_timing::Released {
            frame, finished_frame: finished, done_serial: done, handles, mappings,
            pinned: popped_count - handles - mappings, handles_start_us, handles_done_us,
        });
    }
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
fn wait_for_gpu() {
    wait_for_serial(super::queue::pending_token());
}

/// Waits until the GPU has finished submission token `token` (with the same
/// error-state bailout as [`wait_for_gpu`]).
pub(crate) fn wait_for_serial(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let (started, errors) = (std::time::Instant::now(), m.errors());
    while m.completed() < serial {
        if m.errors() > 0 {
            // Once Metal enters an error state, encodeSignalEvent does not fire
            // on ignored command buffers even though completion handlers still
            // advance `m.completed()`. Avoid stalling 2 s per unmap.
            std::thread::sleep(std::time::Duration::from_millis(1));
            if m.errors() != errors || started.elapsed() > std::time::Duration::from_millis(200) {
                break;
            }
            continue;
        }
        if m.wait(serial, std::time::Duration::from_secs(2)) >= serial {
            break;
        }
        if m.errors() != errors {
            break;
        }
        // A submission that never finishes holds this thread, and with it
        // The title, for good and without a word: say so while waiting.
        let waited = started.elapsed().as_secs();
        if waited >= 4 && waited % 10 < 2 {
            tracing::warn!(
                serial,
                completed = m.completed(),
                seconds = waited,
                "metal: an unmapping is still waiting for the GPU to finish a submission"
            );
        }
    }
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if waited > std::time::Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<Handle>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

/// mac: GPU waits on unmapping title memory, for the frame summary: (waits,
/// ns waited). In a 2026-12-04 city run on a 24 GB M5 Pro there were none.
static UNMAP_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (waits, ms waited) since the last call.
pub(crate) fn take_unmap_waits() -> (u64, f64) {
    (UNMAP_WAITS[0].swap(0, Ordering::Relaxed), UNMAP_WAITS[1].swap(0, Ordering::Relaxed) as f64 / 1e6)
}

fn finish_removed(removed: Removed) {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        let started = std::time::Instant::now();
        wait_for_gpu();
        UNMAP_WAITS[0].fetch_add(1, Ordering::Relaxed);
        UNMAP_WAITS[1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    super::pages::free_ids(&removed.ids);
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

pub(crate) fn unwrap(at: usize, len: usize) {
    if super::metal().is_none() {
        return;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { whole(&map, at) } else { len };
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    super::metal()?;
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { whole(&map, at) } else { len };
        remove_in(&mut map, at, len)
    };
    finish_deferred(removed)
}

/// `VICTORY_METAL_UNMAP_BATCH=1` (off unless set). An
/// `XMemUnmap` over many physical-page views (the title's GPU heaps are mapped
/// one 64 KiB view at a time) released each view by itself, taking
/// [`BUILDING`], the wraps and the spans for writing once a view; every heap
/// slot built on a recording thread and every submission reads `BUILDING`.
/// With the switch the views of one unmap are joined into runs and released
/// in one hold of the three ([`unwrap_deferred_batch`]).
pub(crate) fn unmap_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_UNMAP_BATCH");
        if on {
            tracing::info!("VICTORY_METAL_UNMAP_BATCH=1: the views of one unmap are released in one hold of the slot builders' lock");
        }
        on
    })
}

/// The ranges `(start, length)` sorted and joined where they touch or
/// overlap; a length of 0 counts as 1.
fn coalesce_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(at, len)| {
            let end = at.saturating_add(len.max(1));
            (end > at).then_some((at, end))
        })
        .collect();
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        match merged.last_mut() {
            Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
            _ => merged.push((s, e)),
        }
    }
    merged.into_iter().map(|(s, e)| (s, e - s)).collect()
}

/// [`unwrap_deferred`] of every range of `ranges` (each with its length) in
/// one hold of `BUILDING`, the wraps and the spans: the serial to wait for
/// if any of them needs one.
pub(crate) fn unwrap_deferred_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if let [(at, len)] = *ranges {
        return unwrap_deferred(at, len);
    }
    if ranges.is_empty() {
        return None;
    }
    super::metal()?;
    let runs = coalesce_ranges(ranges);
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        remove_ranges_in(&mut map, &runs)
    };
    finish_deferred(removed)
}

/// What [`unwrap_deferred`] does with what it took out, outside the locks:
/// the serial to wait for, if in-flight GPU work may still use any of it.
fn finish_deferred(removed: Removed) -> Option<u64> {
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits()`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

/// What a release that names only the start `at` releases: the commit
/// wrapped as steps that began there (which is forgotten), else the wrap
/// starting there.
fn whole(map: &BTreeMap<usize, Wrap>, at: usize) -> usize {
    SPLIT.lock().unwrap_or_else(|e| e.into_inner()).remove(&at).unwrap_or_else(|| map.get(&at).map_or(1, |w| w.len))
}

fn remove_in(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> Removed {
    remove_ranges_in(map, &[(at, len)])
}

/// [`remove_in`] of every range `(start, length)` of `ranges`, in their
/// order, the spans' lock taken once.
fn remove_ranges_in(map: &mut BTreeMap<usize, Wrap>, ranges: &[(usize, usize)]) -> Removed {
    let mut removed = Removed::default();
    // Spans over any of it go first (with their typed views).
    {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        for &(at, len) in ranges {
            let end = at.saturating_add(len.max(1));
            let gone: Vec<(usize, usize)> = spans.range(..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k).collect();
            for key in gone {
                if let Some(w) = spans.remove(&key) {
                    removed.any_unmapped = true;
                    removed.needs_wait = true;
                    if let Some(id) = w.id
                        && super::pages::unmap_pair(id)
                    {
                        removed.ids.push(id);
                    }
                    removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                    if w.owned {
                        removed.wraps.push(w);
                    }
                }
            }
        }
    }
    for &(at, len) in ranges {
        // Wraps never overlap: walking back from the end, the ones that reach
        // past `at` come first, and the first that ends before it ends the run.
        let end = at.saturating_add(len);
        let overlapping: Vec<usize> =
            map.range(..end).rev().take_while(|&(&start, w)| start + w.len > at).map(|(&start, _)| start).collect();
        for start in overlapping {
            if let Some(w) = map.remove(&start) {
                removed.any_unmapped = true;
                let mut exposed = false;
                if let Some(id) = w.id {
                    let left = &*map;
                    let (live, was_exposed) =
                        super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                    if live {
                        removed.ids.push(id);
                    }
                    exposed = was_exposed;
                }
                let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
                let touched = w.touched.load(Ordering::Acquire);
                if touched || exposed || !views.is_empty() {
                    removed.needs_wait = true;
                }
                removed.views.extend(views);
                let w_len = w.len;
                if w.owned {
                    removed.wraps.push(w);
                }
                WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
            }
        }
    }
    if removed.needs_wait {
        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
/// mac: objects waiting for release, for the frame summary: (pinned by a
/// list or submission, gone but still pinned, in the grave). Buried or grave
/// counts that only grow mean objects are never released.
pub(crate) fn held() -> (usize, usize, usize) {
    let (pinned, buried) = PIN_STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or((0, 0), |s| (s.counts.len(), s.buried.len()));
    (pinned, buried, GRAVE.lock().unwrap_or_else(|e| e.into_inner()).len())
}

/// mac: what is wrapped now, as (count, bytes): buffers of their own over
/// title memory, slices of a physical section's buffer, and spans that are
/// buffers of their own over views of sections (the same pages a second
/// time). For the line `VICTORY_METAL_HITCH_MS` adds to the frame summary.
pub(crate) fn wrapped_by_kind() -> [(usize, usize); 4] {
    let mut kinds = [(0, 0); 4];
    for w in WRAPS.read().unwrap_or_else(|e| e.into_inner()).values() {
        let kind = usize::from(!w.owned);
        kinds[kind] = (kinds[kind].0 + 1, kinds[kind].1 + w.len);
    }
    for w in SPANS.read().unwrap_or_else(|e| e.into_inner()).values() {
        let kind = if w.owned { 2 } else { 3 };
        kinds[kind] = (kinds[kind].0 + 1, kinds[kind].1 + w.len);
    }
    kinds
}

/// mac: the title memory wrapped as buffers of their own, (address, bytes).
pub(crate) fn own_ranges() -> Vec<(usize, usize)> {
    WRAPS.read().unwrap_or_else(|e| e.into_inner()).iter().filter(|(_, w)| w.owned).map(|(&at, w)| (at, w.len)).collect()
}

/// mac, diagnostics (`VICTORY_METAL_ZERO_SCAN=1`, off unless set): once, late
/// in a run, how much of the title memory that is wired for the GPU has
/// never been written: 16 KiB pages that are all zero, in the physical
/// sections and in the wraps that are buffers of their own. Both are wired
/// whole, touched or not. Read through the kernel, on a thread of its own.
pub(crate) fn zero_scan(frame: u64) {
    static DONE: AtomicBool = AtomicBool::new(false);
    if frame < 2500 || std::env::var_os("VICTORY_METAL_ZERO_SCAN").is_none() || DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let sections = crate::alias::metal_physical_ranges();
    let own = own_ranges();
    let _ = std::thread::Builder::new().name("victory zero scan".into()).spawn(move || {
        const HOST_PAGE: usize = 16 << 10;
        let count = |ranges: &[(usize, usize)]| {
            let mut page = vec![0u8; HOST_PAGE];
            let (mut pages, mut zero, mut unread) = (0u64, 0u64, 0u64);
            for &(at, len) in ranges {
                for offset in (0..len).step_by(HOST_PAGE) {
                    pages += 1;
                    if !crate::host::read_into((at + offset) as *const u8, &mut page) {
                        unread += 1;
                    } else if page.iter().all(|&b| b == 0) {
                        zero += 1;
                    }
                }
            }
            (pages, zero, unread)
        };
        let mib = |pages: u64| pages * HOST_PAGE as u64 >> 20;
        for (name, ranges) in [("the physical sections", &sections), ("wraps that are buffers of their own", &own)] {
            let began = std::time::Instant::now();
            let (pages, zero, unread) = count(ranges);
            tracing::info!(
                frame,
                ranges = ranges.len(),
                mib = mib(pages),
                zero_mib = mib(zero),
                unread_mib = mib(unread),
                seconds = format_args!("{:.1}", began.elapsed().as_secs_f64()),
                "metal zero scan (VICTORY_METAL_ZERO_SCAN): pages that are all zero in {name}"
            );
        }
        // The larger wraps one by one: which commits are mostly untouched.
        let mut large: Vec<(usize, usize)> = own.iter().copied().filter(|&(_, len)| len >= 64 << 20).collect();
        large.sort_by_key(|&(_, len)| std::cmp::Reverse(len));
        for (at, len) in large.into_iter().take(12) {
            let (pages, zero, unread) = count(&[(at, len)]);
            // Where the written pages lie: MiB written in each 32 MiB of the wrap.
            let map: Vec<String> = (0..len)
                .step_by(32 << 20)
                .map(|offset| {
                    let (pages, zero, unread) = count(&[(at + offset, (len - offset).min(32 << 20))]);
                    mib(pages - zero - unread).to_string()
                })
                .collect();
            tracing::info!(
                at = format_args!("{at:#x}"),
                mib = mib(pages),
                zero_mib = mib(zero),
                unread_mib = mib(unread),
                written_by_32_mib = map.join(" "),
                "metal zero scan: one wrap of its own"
            );
        }
        for &(at, len) in &sections {
            let map: Vec<String> = (0..len)
                .step_by(32 << 20)
                .map(|offset| {
                    let (pages, zero, unread) = count(&[(at + offset, (len - offset).min(32 << 20))]);
                    mib(pages - zero - unread).to_string()
                })
                .collect();
            tracing::info!(mib = len >> 20, written_by_32_mib = map.join(" "), "metal zero scan: one physical section");
        }
    });
}

pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(wraps: &[(usize, usize, u64)]) -> BTreeMap<usize, Wrap> {
        wraps
            .iter()
            .map(|&(at, len, gpu)| {
                (
                    at,
                    Wrap {
                        len,
                        handle: at as u64,
                        base_offset: 0,
                        gpu,
                        id: Some(at as u32 >> 16),
                        wrap_id: at as u64,
                        owned: true,
                        touched: AtomicBool::new(false),
                        lazy: AtomicBool::new(false),
                    },
                )
            })
            .collect()
    }

    /// The views of one unmap are joined into runs.
    #[test]
    fn ranges_that_touch_or_overlap_are_joined() {
        let out = coalesce_ranges(&[
            (0x3_0000, 0x1_0000),
            (0x1_0000, 0x1_0000),
            (0x2_0000, 0x1_0000),
            (0x8_0000, 0x2_0000),
            (0x9_0000, 0x2_0000),
        ]);
        assert_eq!(out, vec![(0x1_0000, 0x3_0000), (0x8_0000, 0x3_0000)]);
        assert_eq!(coalesce_ranges(&[(0x5_0000, 0)]), vec![(0x5_0000, 1)], "a length of 0 counts as 1");
        assert_eq!(coalesce_ranges(&[(usize::MAX, 0x1_0000)]), vec![], "nothing past the address space");
        assert!(coalesce_ranges(&[]).is_empty());
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 << 16)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer span is tracked");
        }
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address()` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// `VICTORY_METAL_WRAP_SITES=1` (diagnostics, off by default): which call sites ask for title memory no wrap holds
/// (misses, address 0) or ranges that run past their wrap with no span over them (crossings: the place handed out
/// is the first wrap's, `left` bytes long, so a consumer using `len` bytes reads past its buffer). Each crossing and
/// each site's first miss is described (where the run of adjacent wraps stops: a gap, and the memory there as
/// `VirtualQuery` sees it, or a run Metal would not wrap); [`sites::report`] logs the tally per site every 5 s.
pub(crate) mod sites {
    use std::collections::BTreeMap;
    use std::panic::Location;
    use std::sync::{Mutex, OnceLock};

    use super::Wrap;

    pub(crate) const MISS: usize = 0;
    pub(crate) const CROSSING: usize = 1;
    pub(crate) const NULL: usize = 2;
    const KINDS: [&str; 3] = ["miss", "crossing", "null"];

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_WRAP_SITES"))
    }

    /// Per (kind, file, line): count since the last report, and in all.
    static SITES: Mutex<BTreeMap<(usize, &'static str, u32), (u64, u64)>> = Mutex::new(BTreeMap::new());
    static DESCRIBED: Mutex<u64> = Mutex::new(0);

    pub(crate) fn note(kind: usize, at: &'static Location<'static>, va: u64, len: u64, left: u64, map: Option<&BTreeMap<usize, Wrap>>) {
        let first = {
            let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
            let e = sites.entry((kind, at.file(), at.line())).or_default();
            e.0 += 1;
            e.1 += 1;
            e.1 == 1
        };
        let describe = {
            let mut n = DESCRIBED.lock().unwrap_or_else(|e| e.into_inner());
            let go = kind == CROSSING && (*n < 60 || (*n).is_multiple_of(500)) || first;
            if kind == CROSSING {
                *n += 1;
            }
            go
        };
        if describe {
            let why = map.map_or_else(String::new, |m| why(m, va as usize, len as usize));
            tracing::warn!(
                kind = KINDS[kind],
                site = format_args!("{}:{}", at.file(), at.line()),
                va = format_args!("{va:#x}"),
                len,
                left,
                why = why.as_str(),
                "metal: title memory past its wrap"
            );
        }
    }

    /// Where the run of adjacent wraps from `va` stops before `va + len`.
    fn why(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> String {
        let end = va.saturating_add(len);
        let Some((&first, w)) = map.range(..=va).next_back().filter(|(s, w)| **s + w.len > va) else {
            let next = map.range(va..).next().map_or(0, |(s, _)| s - va);
            return format!("no wrap holds it (next wrap +{next:#x}); {}", query(va));
        };
        let mut run_end = first + w.len;
        let mut pieces = 1;
        let mut sections = std::collections::BTreeSet::new();
        sections.insert(w.handle);
        while run_end < end {
            match map.get(&run_end) {
                Some(n) => {
                    sections.insert(n.handle);
                    run_end += n.len;
                    pieces += 1;
                }
                None => {
                    let next = map.range(run_end..).next().map_or(0, |(s, _)| s - run_end);
                    return format!(
                        "gap at +{:#x} after {pieces} wraps ({} buffers), next wrap +{next:#x} past it; there: {}",
                        run_end - va,
                        sections.len(),
                        query(run_end)
                    );
                }
            }
        }
        format!("run of {pieces} wraps over {} buffers reaches the end: span refused", sections.len())
    }

    fn query(at: usize) -> String {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return "VirtualQuery failed".into();
        }
        format!(
            "state {:#x} type {:#x} protect {:#x}, region {:#x} + {:#x} (alloc base {:#x})",
            info.State, info.Type, info.Protect, info.BaseAddress as usize, info.RegionSize, info.AllocationBase as usize
        )
    }

    /// The tally per site since the last call (every 5 s from the frame summary).
    pub(crate) fn report() {
        if !on() {
            return;
        }
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let mut line = String::new();
        for ((kind, file, l), (now, all)) in sites.iter_mut() {
            if *now != 0 {
                line.push_str(&format!(" {} {file}:{l} {now} ({all});", KINDS[*kind]));
                *now = 0;
            }
        }
        if !line.is_empty() {
            tracing::info!("metal: title memory past its wrap by site (5 s, in all):{line}");
        }
    }
}
