//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.
//!
//! Under Rosetta (Wine on macOS) memory is tracked only when asked for, with
//! the stores Rosetta cannot resume rewritten at load time: see
//! [`fault_tracking`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

mod striped;

/// `VICTORY_WATCH_STRIPES=1` (off unless set): a
/// block's protection changes under the lock of its 4 MiB stripe and outside
/// the guard lock, which is held only to read and change the tables
/// ([`striped`]). Read once: the two ways do not mix in one process.
fn stripes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WATCH_STRIPES");
        if on {
            tracing::info!("VICTORY_WATCH_STRIPES=1: protection calls run under 4 MiB stripe locks, outside the guard lock");
        }
        on
    })
}

/// Whether title writes may fault into a tracker: the guards here and the
/// write watch of the runtime's pools (`victory_hle`'s `XMemVirtualAlloc`,
/// which Wine emulates with page protection). Every store that hits a
/// tracked page must be resumed after the fault. Rosetta cannot resume
/// some: it prints `unexpectedly need to EmulateForward on a synchronous
/// exception` and the process hangs. On macOS 27
/// those are AVX masked stores that start in writable memory and end in a
/// protected page, and `vcvtps2ph` stores anywhere in one; the loader
/// rewrites both as plain stores whenever tracking runs under Rosetta
/// ([`stores_need_patching`]). Earlier Rosetta also stops on a plain 32-byte
/// `vmovups` across pages (macOS 26.6), and a run hung on an M1 with
/// both switches on, so under Rosetta tracking stays off unless
/// `VICTORY_FAULT_TRACKING=1` asks for it. Without tracking, copies take
/// their memory whole every time, as they do for memory that is not the
/// runtime's (tens of GB per world frame). `0` turns tracking off
/// anywhere. Tests keep it on: their stores do not cross pages.
pub fn fault_tracking() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        decide(
            std::env::var("VICTORY_FAULT_TRACKING").ok().as_deref(),
            cfg!(test) || !rosetta(),
        )
    });
    *ON
}

/// Whether tracking runs under Rosetta, so the stores Rosetta cannot resume
/// after a fault must be rewritten at load time (`victory_loader::masked`).
pub fn stores_need_patching() -> bool {
    fault_tracking() && rosetta()
}

/// `fault_tracking` from the variable's value and the default.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether x86-64 code here runs under Rosetta: Wine on macOS, whose
/// x86-64 Wine only runs that way on the Apple silicon Macs D3DMetal needs.
pub fn rosetta() -> bool {
    use std::ffi::{CStr, c_char};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
    // SAFETY: ntdll is always loaded and both names end with a NUL. Wine's
    // `wine_get_host_version` (cdecl, two out pointers) sets them to static
    // strings: the host's `uname` system name and release.
    unsafe {
        let Some(f) = GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_host_version".as_ptr().cast(),
        ) else {
            return false;
        };
        let f: HostVersion = std::mem::transmute(f);
        let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
        f(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
    }
}

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty),
/// whether it is a host buffer copy's (the only trackers [`retake`] marks),
/// and (mac, `VICTORY_HOT_OPEN`) how many of its takes in a row found each
/// page changed; and (mac, `VICTORY_NMT_PAGES`) what kind of tracker it is;
/// and (mac, `VICTORY_WATCH_SUBPAGES`) the bytes it tracks, `[start, end)`.
struct Changed(
    Mutex<BTreeSet<usize>>,
    Mutex<Saved>,
    Option<u32>,
    bool,
    Mutex<BTreeMap<usize, (u64, u32)>>,
    crate::nmt_pages::Kind,
    (usize, usize),
    /// Set while [`Saved`] may hold armed ranges or
    /// saved bytes, so that `taken` and `save` do not take its lock for a
    /// tracker nothing was armed in.
    std::sync::atomic::AtomicBool,
);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]).
#[derive(Default)]
struct Saved {
    /// The armed pages as runs `[first, last)`, sorted, apart and not
    /// touching (runs armed that meet merge): a root view declares its
    /// copy from its address to the end, the world's 174 MB heap many
    /// times a submission, and a set entry per page cost 30 microseconds a
    /// declaration; descriptor tables arm many sub-ranges end to end, and
    /// the write handler checks a page under the guards' lock.
    armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    unarmed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Saved {
    /// Whether page `page` is armed.
    fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale.
    fn taken(&self, page: usize) {
        if !self.7.load(Ordering::Acquire) {
            return;
        }
        self.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page);
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        if !self.7.load(Ordering::Acquire) {
            return;
        }
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

struct Guards {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// `VICTORY_VETTED_PAGES=1`: pages found to be
    /// the runtime's GPU memory when they were last guarded, with the page
    /// their region was known to end before: guarded again after a write
    /// opened them, they are not asked about again. Forgotten when the
    /// runtime maps or unmaps them and when no tracker holds them any more.
    vetted: BTreeMap<usize, usize>,
    /// mac (`VICTORY_HOT_OPEN`): pages left unguarded because the title
    /// writes them at every take, with the takes since; every tracker
    /// holding one keeps it changed, so it is copied at each take.
    open: BTreeMap<usize, AtomicU32>,
    /// mac (`VICTORY_WATCH_SUBPAGES`): guarded blocks with 4 KiB pages given
    /// write access back because no tracker's bytes lie on them, a bit a
    /// page. A block is here only while it is in `protected`.
    exempt: BTreeMap<usize, u16>,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: BTreeSet<usize>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

impl Guards {
    fn is_watched(&self, page: usize) -> bool {
        self.holders.contains_key(&page)
            || self.alias_of.get(&page).is_some_and(|o| o.iter().any(|a| self.holders.contains_key(a)))
    }

    fn add_alias_link(&mut self, x: usize, y: usize) -> bool {
        let links = self.alias_of.entry(x).or_default();
        if links.contains(&y) {
            return false;
        }
        let was_many = links.len() > crate::nmt_pages::MANY_VIEWS;
        links.push(y);
        if !was_many && links.len() > crate::nmt_pages::MANY_VIEWS {
            MANY_VIEW_PAGES.fetch_add(1, Ordering::Release);
        }
        true
    }

    fn remove_alias_page_into(&mut self, page: usize, unlinked: &mut Vec<usize>) {
        if let Some(others) = self.alias_of.remove(&page) {
            if others.len() > crate::nmt_pages::MANY_VIEWS {
                MANY_VIEW_PAGES.fetch_sub(1, Ordering::Release);
            }
            for other in others {
                if let Some(links) = self.alias_of.get_mut(&other) {
                    let was_many = links.len() > crate::nmt_pages::MANY_VIEWS;
                    links.retain(|&p| p != page);
                    if was_many && links.len() <= crate::nmt_pages::MANY_VIEWS {
                        MANY_VIEW_PAGES.fetch_sub(1, Ordering::Release);
                    }
                    if links.is_empty() {
                        self.alias_of.remove(&other);
                    }
                    unlinked.push(other);
                }
            }
        }
    }

    /// Block `page` leaves the guard set, and with it the table of its
    /// 4 KiB pages left open: true if it was guarded. The caller gives it
    /// write access back ([`striped`]).
    fn unprotect(&mut self, page: usize) -> bool {
        self.exempt.remove(&page);
        self.protected.remove(&page)
    }
}

/// Number of pages whose `alias_of` list exceeds `MANY_VIEWS` (64). Maintained
/// at every `alias_of` mutation so `take_many` / `take_guarded` skip the
/// `split_many_views` `GUARDS.read()` pass completely when zero.
static MANY_VIEW_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Detailed per-frame breakdown (only formatted when `VICTORY_METAL_STATS` is active):
/// `[0]` stripe-lock wait us, `[1]` GUARDS wait us, `[2]` VP from `on_write`,
/// `[3]` VP from `protect_ro_runs` (batch), `[4]` VP from `protect_ro_runs` (1-page fallback),
/// `[5]` VP from `open_ranges`/`open_free`/`open_pages`, `[6]` read-ahead extra pages,
/// `[7]` global heap fault delta == +1, `[8]` global heap fault delta in 2..=16,
/// `[9]` global heap fault delta == -1, `[10]` global heap fault jump.
static DIAG: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// `take_many` sub-phase breakdown (timed only when `VICTORY_METAL_STATS` is on):
/// `[0..6]` = col/srt/rd/ask/prt/spl us, `[6]` = unknown pages asked, `[7]` = need_write pages,
/// `[8]` = same-frame repeat heap faults, `[9]` = total heap faults,
/// `[10]` = streak gap==1, `[11]` = streak gap 2..=4, `[12]` = streak gap>4/first.
static TM_DIAG: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

static LAST_HEAP_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lock-free table of pages (and their aliases) that recently suffered a CPU
/// write fault in `on_write`, encoding `(((frame as u32) + 1) << 32) | (page & 0xFFFF_FFFF)`.
/// Fixed and never allocated so the fault handler can record faults without
/// allocating, letting `VICTORY_HOT_OPEN` promote genuinely CPU-faulting pages
/// (including aliased staging/texture pairs) while leaving DirectStorage-only
/// streaming pages guarded.
static FAULTED_PAGES: [AtomicU64; 1 << 15] = [const { AtomicU64::new(0) }; 1 << 15];

#[inline]
fn faulted_slot(page: usize) -> &'static AtomicU64 {
    &FAULTED_PAGES[((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 49) as usize % FAULTED_PAGES.len()]
}

#[inline]
fn note_faulted(page: usize) {
    let frame = u64::from((crate::frame::current() as u32).wrapping_add(1));
    let entry = (frame << 32) | ((page as u64) & 0xFFFF_FFFF);
    faulted_slot(page).store(entry, Ordering::Release);
}

#[inline]
fn faulted_this_frame(page: usize, frame: u64) -> bool {
    let entry = faulted_slot(page).load(Ordering::Acquire);
    if entry == 0 || (entry & 0xFFFF_FFFF) != ((page as u64) & 0xFFFF_FFFF) {
        return false;
    }
    let recorded = ((entry >> 32) as u32).wrapping_sub(1);
    recorded == frame as u32
}

#[inline]
fn faulted_recently(page: usize, frame: u64) -> bool {
    let entry = faulted_slot(page).load(Ordering::Acquire);
    if entry == 0 || (entry & 0xFFFF_FFFF) != ((page as u64) & 0xFFFF_FFFF) {
        return false;
    }
    let recorded = ((entry >> 32) as u32).wrapping_sub(1);
    (frame as u32).wrapping_sub(recorded) <= 1
}

/// Clears recent-fault markers for `[first, last)` when memory is remapped or
/// no tracker holds it any more so a reused VA never inherits an old fault.
fn forget_faulted(first: usize, last: usize) {
    for page in first..last {
        let slot = faulted_slot(page);
        let cur = slot.load(Ordering::Relaxed);
        if cur != 0 && (cur & 0xFFFF_FFFF) == ((page as u64) & 0xFFFF_FFFF) {
            let _ = slot.compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

/// A reader-writer
/// lock, taken shared by lookups that change nothing where
/// `VICTORY_NMT_COPIES` asks for it ([`guards_read`]); everything else, and
/// everything without the switch, takes it for writing ([`guards`]).
static GUARDS: std::sync::RwLock<Guards> = std::sync::RwLock::new(Guards {
    protected: BTreeSet::new(),
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    vetted: BTreeMap::new(),
    open: BTreeMap::new(),
    exempt: BTreeMap::new(),
    #[cfg(feature = "diagnostics")]
    written: BTreeSet::new(),
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet::new(),
});

/// mac: since the last frame line, microseconds threads waited for the
/// guard lock (in the title's write faults, elsewhere), microseconds in
/// protection calls and their number ([`frame_line`]). A lock taken at once
/// is not timed; a clock read costs a Wine call.
static TIMES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether pages guarded before are guarded again without asking what memory
/// they are (`VICTORY_VETTED_PAGES=1`; off by default).
fn vetted_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_VETTED_PAGES"))
}

/// mac: since the last frame line, the exceptions the write-fault handler
/// (the first vectored handler) saw: write faults that opened a guarded
/// block, that found it writable already (another thread's fault opened it),
/// that were not ours, and every other exception.
static FAULTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn fault(kind: usize) {
    #[cfg(test)]
    if kind == 0 {
        tests::OPENING_FAULTS.with(|n| n.set(n.get() + 1));
    }
    FAULTS[kind].fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    /// mac: whether this thread is in the write-fault handler ([`TIMES`]).
    static IN_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A protection call `f`, timed and counted ([`TIMES`]).
fn timed_protect(f: impl FnOnce() -> bool) -> bool {
    let started = std::time::Instant::now();
    let done = f();
    TIMES[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    TIMES[3].fetch_add(1, Ordering::Relaxed);
    done
}

/// `VICTORY_OPENED_FAULTS=1` (off by default):
/// blocks a title write fault opened that nothing has guarded since, by a
/// slot their number picks (0: none). Set under the guard lock by the fault
/// that opened the block, after every tracker holding it was marked;
/// cleared before the block is guarded again (and when it is remapped or
/// no tracker holds it); read without the lock by a fault on a block
/// another thread's fault opened meanwhile, which then has nothing to do.
/// One block's entry may push out another's: that one's next fault takes
/// the lock, as before. Fixed and never allocated: the handler writes it.
static OPENED_BLOCKS: [AtomicU64; 1 << 12] = [const { AtomicU64::new(0) }; 1 << 12];

/// Whether faults on blocks found open skip the lock (`VICTORY_OPENED_FAULTS`).
fn opened_faults() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_OPENED_FAULTS"))
}

fn opened_slot(page: usize) -> &'static AtomicU64 {
    &OPENED_BLOCKS[((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize % OPENED_BLOCKS.len()]
}

/// A title write fault opened `page` (under the guard lock).
fn note_opened(page: usize) {
    if opened_faults() {
        opened_slot(page).store(page as u64 + 1, Ordering::Release);
    }
}

/// `[first, last)` is about to be guarded, or shows something new: not
/// open from a fault any more.
fn forget_opened(first: usize, last: usize) {
    if opened_faults() {
        for page in first..last {
            let _ = opened_slot(page).compare_exchange(page as u64 + 1, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

/// Whether a fault opened `page` and nothing guarded it since.
fn opened(page: usize) -> bool {
    opened_faults() && opened_slot(page).load(Ordering::Acquire) == page as u64 + 1
}

thread_local! {
    /// The last block this thread found open, and how many faults in a row
    /// it has had there: past three it takes the lock, should the block be
    /// read-only for another reason.
    static FOUND_OPEN: std::cell::Cell<(usize, u8)> = const { std::cell::Cell::new((0, 0)) };
    /// The block after the last this thread's write
    /// fault opened, and how many faults in a row landed right there: a
    /// thread writing through memory in order (`VICTORY_WATCH_READ_AHEAD`).
    static LAST_FAULT: std::cell::Cell<(usize, u8)> = const { std::cell::Cell::new((0, 0)) };
}

/// mac: the end of the frame line, per frame over `frames` frames: the
/// guard lock's waits and the protection calls.
pub(crate) fn frame_line(frames: f64) -> String {
    let [faults, others, protect, calls, vetted] =
        TIMES.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let [opened, writable, foreign, other, found] =
        FAULTS.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    // The stripes' counts (`VICTORY_WATCH_STRIPES`).
    let striped = if stripes() {
        let d = DIAG.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
        for t in &TM_DIAG {
            t.store(0, Ordering::Relaxed);
        }
        format!(
            "; stripes (VICTORY_WATCH_STRIPES): {:.1} ms of the waits for a stripe's lock, protection calls {:.0} in faults, \
             {:.0} guarding runs and {:.0} single blocks, {:.0} opening; {:.0} blocks opened ahead (VICTORY_WATCH_READ_AHEAD)",
            d[0] / 1e3,
            d[2],
            d[3],
            d[4],
            d[5],
            d[6]
        )
    } else {
        String::new()
    };
    format!(
        "; guard lock waits {:.1} ms ({:.1} ms of it in write faults), protection calls {:.1} ms ({calls:.0}), {vetted:.0} pages guarded again unasked (VICTORY_VETTED_PAGES); \
         exceptions {:.0}: write faults {opened:.0} opened a guarded block, {writable:.0} found it writable, \
         {foreign:.0} not ours, {found:.0} found it open (no lock, VICTORY_OPENED_FAULTS), {other:.0} others{}{striped}",
        (faults + others) / 1e3,
        faults / 1e3,
        protect / 1e3,
        opened + writable + foreign + other + found,
        open_line(frames)
    )
}

thread_local! {
    /// Whether this thread holds the guard lock. A guarded block it faults
    /// on then is one the lock's own work touched (an allocation made
    /// under the lock landed in a guarded block of the host heap, which
    /// title XMem blocks share), and taking the lock again would hang it.
    /// A count, for a stripe's lock counts as one
    /// too ([`striped`]) and is held together with the guard lock.
    static HOLDING_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Blocks opened by faults taken under the guard lock, for its next holder
/// to mark changed (0: free slot). Fixed: the handler must not allocate.
static OPENED_UNDER_LOCK: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

/// Whether any block waits in them: the next holder of the lock scans
/// [`OPENED_UNDER_LOCK`] only when one was opened, not on every take. Only
/// touched while the lock is held, so a clear scan leaves no block behind.
static OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Counts [`open_under_lock`]'s calls, so that a
/// thread that made blocks read-only outside the guard lock under their
/// stripe's ([`striped`]) can tell that one may have been opened under it
/// before it puts them into `protected`.
static OPENED_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fault on the block `page` by the thread holding the guard lock: write
/// access back now, marked changed by the lock's next holder.
// shortcut: assumes a read-only block this thread writes while
// holding the lock is one of ours; with all 64 slots taken the block stays
// open without being marked (counted); a bigger table if that shows up.
fn open_under_lock(page: usize) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block of this process; fails harmlessly if it is gone.
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    OPENED_SEQ.fetch_add(1, Release);
    if OPENED_UNDER_LOCK.iter().any(|s| s.compare_exchange(0, page, AcqRel, Relaxed).is_ok()) {
        OPENED.store(true, Release);
    } else {
        static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LOST.fetch_add(1, Relaxed);
    }
}

/// The guard lock, held while this lives. With diagnostics, timed for the
/// line that took it ([`held_times`]).
struct Held {
    guard: Option<std::sync::RwLockWriteGuard<'static, Guards>>,
    #[cfg(feature = "diagnostics")]
    since: std::time::Instant,
    #[cfg(feature = "diagnostics")]
    line: u32,
}

/// All threads' contended waits for the guard lock since the start, in
/// microseconds: never reset, for a long frame's line (`crate::metal`,
/// `VICTORY_METAL_HITCH_MS`) to take the difference of.
static GUARD_WAITED_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`GUARD_WAITED_US`].
pub(crate) fn guard_waited_us() -> u64 {
    GUARD_WAITED_US.load(std::sync::atomic::Ordering::Relaxed)
}

/// A contended wait for the guard lock that began at `started`, timed
/// ([`TIMES`]) and by thread (`crate::serial_clocks`).
fn waited_for_guards(started: std::time::Instant) -> u64 {
    let k = usize::from(!IN_FAULT.with(|f| f.get()));
    let waited = started.elapsed().as_micros() as u64;
    GUARD_WAITED_US.fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
    TIMES[k].fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
    // mac: and by thread (`crate::serial_clocks`), log only.
    use crate::serial_clocks::Role;
    let role = if k == 0 {
        Role::Fault
    } else if rayon::current_thread_index().is_some() {
        Role::Worker
    } else if crate::host::holds_submissions() {
        Role::Holder
    } else {
        Role::Other
    };
    crate::serial_clocks::guard_wait(role, waited);
    waited
}

#[track_caller]
fn guards() -> Held {
    use std::sync::atomic::Ordering::AcqRel;
    // mac: a wait for the lock is timed ([`TIMES`]).
    let guard = match GUARDS.try_write() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.write().unwrap_or_else(|e| e.into_inner());
            waited_for_guards(started);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    let mut held = Held {
        guard: Some(guard),
        #[cfg(feature = "diagnostics")]
        since: std::time::Instant::now(),
        #[cfg(feature = "diagnostics")]
        line: std::panic::Location::caller().line(),
    };
    if OPENED.swap(false, AcqRel) {
        for slot in &OPENED_UNDER_LOCK {
            let page = slot.swap(0, AcqRel);
            if page != 0 {
                if stripes() {
                    // `open_under_lock` gave write access back already.
                    held.unprotect(page);
                    striped::mark_changed_with_aliases(&mut held, page, page + 1, false);
                } else {
                    changed(&mut held, page, page + 1, false);
                }
            }
        }
    }
    held
}

/// The guard lock held shared ([`guards_read`]).
struct Shared(Option<std::sync::RwLockReadGuard<'static, Guards>>);

impl Drop for Shared {
    fn drop(&mut self) {
        drop(self.0.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// The guard lock held for a lookup: shared, or for writing without
/// `VICTORY_NMT_COPIES=locks` (as before).
enum Look {
    Shared(Shared),
    Sole(Held),
}

impl std::ops::Deref for Look {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        match self {
            Look::Shared(s) => s.0.as_ref().expect("held until dropped"),
            Look::Sole(h) => h,
        }
    }
}

/// The
/// guard lock for a lookup that changes nothing in it, shared with other
/// lookups where `VICTORY_NMT_COPIES` asks for it (`crate::nmt_copies::
/// locks`), else taken for writing as before. The trackers' own sets have
/// their own locks, which are taken after this one either way.
///
/// Ours: a holder counts as holding the lock ([`HOLDING_DEPTH`]), so a fault of
/// its own on a guarded block is opened and left for the next writer to
/// mark ([`open_under_lock`]), as under the lock for writing; the blocks
/// opened so that wait there ([`OPENED`]) until then. A shared holder takes
/// only the trackers' locks after it, which no thread holds while it waits
/// for the guard lock, so writers waiting cannot hang it; and it never takes
/// the guard lock again before letting go (a writer waiting in between
/// would hang them both).
#[track_caller]
fn guards_read() -> Look {
    if !crate::nmt_copies::locks() {
        return Look::Sole(guards());
    }
    let guard = match GUARDS.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.read().unwrap_or_else(|e| e.into_inner());
            waited_for_guards(started);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    Look::Shared(Shared(Some(guard)))
}

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.guard.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.guard.as_mut().expect("held until dropped")
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

impl Drop for Held {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let us = self.since.elapsed().as_micros() as u64;
            let line = u64::from(self.line);
            if let Some(slot) = HELD
                .iter()
                .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
            {
                slot[1].fetch_add(us, Relaxed);
                slot[2].fetch_max(us, Relaxed);
            }
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| g.alias_of.get(&p).into_iter().flatten().map(move |&a| (p, a)))
        .collect()
}

/// Guards the other mappings of taken pages, returning those that still
/// have an unguarded mapping (cannot be taken yet).
///
/// `asked`: what Windows said of pages before the lock was taken
/// ([`protect_asked`]).
fn guard_aliases(g: &mut Guards, pairs: &[(usize, usize)], asked: &[(usize, Option<usize>)]) -> BTreeSet<usize> {
    if pairs.is_empty() {
        return BTreeSet::new();
    }
    let others: Vec<usize> = pairs.iter().map(|&(_, a)| a).collect();
    let guarded: BTreeSet<usize> = protect_asked(g, &others, &mut Vec::new(), asked).into_iter().collect();
    pairs
        .iter()
        .filter(|(_, a)| !guarded.contains(a))
        .map(|&(p, _)| p)
        .collect()
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Texture)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Copy)
}

/// mac: [`track`] for a shader-visible descriptor heap in title memory, the
/// same but for its kind (counted, `VICTORY_NMT_PAGES`).
pub(crate) fn track_heap(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Heap)
}

/// [`track_as`] for many ranges `(start, length,
/// views)`: what Windows says of their pages is asked outside the guard
/// lock, and all are registered in one hold of it.
fn track_as_many(reqs: &[(usize, usize, bool)], kind: crate::nmt_pages::Kind) -> Vec<Option<Tracked>> {
    if reqs.is_empty() || !fault_tracking() {
        return (0..reqs.len()).map(|_| None).collect();
    }
    let copy = kind == crate::nmt_pages::Kind::Copy;
    let mut prepared: Vec<Option<(usize, usize, Vec<usize>, Vec<(usize, usize)>, Arc<Changed>)>> =
        Vec::with_capacity(reqs.len());
    let mut any = false;
    for &(start, len, views) in reqs {
        if len == 0 {
            prepared.push(None);
            continue;
        }
        let end = start + len;
        let pages = runtime_pages(start, end, views);
        if pages.is_empty() {
            prepared.push(None);
            continue;
        }
        let mut untracked: Vec<(usize, usize)> = Vec::new();
        let mut at = start;
        for &page in pages.iter().chain([&usize::MAX]) {
            let (a, b) = (
                (page.saturating_mul(PAGE)).max(start).min(end),
                (page.saturating_add(1).saturating_mul(PAGE)).min(end),
            );
            if at < a {
                untracked.push((at, a));
            }
            at = at.max(b);
        }
        let bit = if untracked.is_empty() { dirty_bit() } else { None };
        set_dirty(bit, true);
        let changed = Arc::new(Changed(
            Mutex::new(pages.iter().copied().collect()),
            Mutex::default(),
            bit,
            copy,
            Mutex::default(),
            kind,
            (start, end),
            std::sync::atomic::AtomicBool::new(false),
        ));
        prepared.push(Some((start, end, pages, untracked, changed)));
        any = true;
    }
    if !any {
        return (0..reqs.len()).map(|_| None).collect();
    }
    install();
    let mut g = guards();
    let check_open = OPEN_PAGES.load(Ordering::Relaxed) > 0;
    let mut to_close = Vec::new();
    for item in prepared.iter().flatten() {
        let (_, _, pages, _, changed) = item;
        for &page in pages {
            g.holders.entry(page).or_default().push(changed.clone());
            if check_open {
                if g.open.contains_key(&page) && (kind == crate::nmt_pages::Kind::Heap || g.holders[&page].len() > 64) {
                    to_close.push(page);
                }
                if let Some(others) = g.alias_of.get(&page) {
                    for &a in others {
                        if g.open.contains_key(&a) {
                            to_close.push(a);
                        }
                    }
                }
            }
        }
    }
    for a in to_close {
        close(&mut g, a);
    }
    // mac: 4 KiB pages left open in guarded blocks that these trackers'
    // bytes lie on are guarded again (`VICTORY_WATCH_SUBPAGES`).
    let mut subs: Vec<(usize, u16)> = Vec::new();
    if !g.exempt.is_empty() {
        for (start, end, pages, _, _) in prepared.iter().flatten() {
            for &page in pages {
                let mask = if kind == crate::nmt_pages::Kind::Texture { sub_mask(page, *start, *end) } else { u16::MAX };
                if stripes() {
                    subs.push((page, mask));
                } else {
                    guard_subs(&mut g, page, mask);
                }
            }
        }
    }
    drop(g);
    if !subs.is_empty() {
        striped::guard_subs_striped(&subs);
    }
    prepared
        .into_iter()
        .map(|item| {
            item.map(|(start, end, _, untracked, changed)| Tracked {
                start,
                end,
                changed,
                untracked,
            })
        })
        .collect()
}

/// Batched [`track`] for many texture ranges: computes `runtime_pages` outside
/// `GUARDS` and registers every tracker's pages under one `GUARDS.write()` hold.
pub(crate) fn track_many(reqs: &[(usize, usize, bool)]) -> Vec<Option<Tracked>> {
    track_as_many(reqs, crate::nmt_pages::Kind::Texture)
}

fn track_as(start: usize, len: usize, views: bool, kind: crate::nmt_pages::Kind) -> Option<Tracked> {
    let copy = kind == crate::nmt_pages::Kind::Copy;
    if len == 0 || !fault_tracking() {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views);
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, copy, Mutex::default(), kind, (start, end), std::sync::atomic::AtomicBool::new(false)));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    // mac: 4 KiB pages left open in guarded blocks that this tracker's bytes
    // lie on are guarded again (`VICTORY_WATCH_SUBPAGES`).
    let mut subs: Vec<(usize, u16)> = Vec::new();
    if !g.exempt.is_empty() {
        for &page in &pages {
            let mask = if kind == crate::nmt_pages::Kind::Texture { sub_mask(page, start, end) } else { u16::MAX };
            if stripes() {
                // Under their stripes, once the guard lock is let go (the
                // tracker starts changed, so it copies after).
                subs.push((page, mask));
            } else {
                guard_subs(&mut g, page, mask);
            }
        }
    }
    // `VICTORY_HOT_OPEN`: a page left open that
    // shows what this tracker's pages show is guarded again; so
    // is one a descriptor heap's tracker or more than 64 now hold.
    if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
        let mut to_close = Vec::new();
        for &page in &pages {
            if g.open.contains_key(&page) && (kind == crate::nmt_pages::Kind::Heap || g.holders[&page].len() > 64) {
                to_close.push(page);
            }
            if let Some(others) = g.alias_of.get(&page) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        to_close.push(a);
                    }
                }
            }
        }
        for a in to_close {
            close(&mut g, a);
        }
    }
    drop(g);
    if !subs.is_empty() {
        striped::guard_subs_striped(&subs);
    }
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// Whether `protect_noting` asks about runs of pages at once
/// (`VICTORY_WATCH_RUNS=1`, off by default).
fn watch_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_WATCH_RUNS"))
}

/// Whether all of `[at, at + len)` lies in one write-watched pool (one
/// lookup: the watch answers for a range only when one watched allocation
/// holds all of it).
fn write_watched_range(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// Whether the page holding `at` is in a write-watched pool (one lookup).
fn write_watched(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let page = at & !(4096 - 1);
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, page as *const _, 4096, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
/// Direct-mapped Metal physical-page reservations (`start -> end`) that do not
/// go through per-page `MapViewOfFile3` views in Wine.
static METAL_PHYSICAL_RESERVATIONS: std::sync::RwLock<std::collections::BTreeMap<usize, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Registers `[base, base + len)` as a direct-mapped Metal physical reservation
/// so write-watch vetting treats it as runtime physical memory without `VirtualQuery`.
pub(crate) fn metal_physical_reserved(base: usize, len: usize) {
    if base != 0 && len != 0 {
        METAL_PHYSICAL_RESERVATIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(base, base.saturating_add(len));
    }
}

/// Removes the direct-mapped Metal physical reservation starting at `base`.
pub(crate) fn metal_physical_released(base: usize) {
    METAL_PHYSICAL_RESERVATIONS.write().unwrap_or_else(|e| e.into_inner()).remove(&base);
}

fn metal_physical_reservation_end(at: usize) -> Option<usize> {
    let map = METAL_PHYSICAL_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().and_then(|(_, &end)| (at < end).then_some(end))
}

fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if views && metal_physical_reservation_end(start).is_some_and(|res_end| res_end >= end) {
        return (first..last).collect();
    }
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        if views && let Some(res_end) = metal_physical_reservation_end(at) {
            let next = res_end.min(end);
            runtime.extend(at / PAGE..next.div_ceil(PAGE));
            at = next;
            continue;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

/// Opens contiguous protected runs among sorted, unheld `free` pages under `g`.
fn open_free_pages(g: &mut Guards, free: &[usize]) {
    let mut run: Option<(usize, usize)> = None;
    for &page in free {
        let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
        if !watched_elsewhere {
            g.vetted.remove(&page);
            forget_opened(page, page + 1);
            if g.protected.contains(&page) {
                match run {
                    Some((first, last)) if last == page => run = Some((first, page + 1)),
                    Some((first, last)) => {
                        open_run(g, first, last);
                        run = Some((page, page + 1));
                    }
                    None => run = Some((page, page + 1)),
                }
                continue;
            }
        }
        if let Some((first, last)) = run.take() {
            open_run(g, first, last);
        }
    }
    if let Some((first, last)) = run.take() {
        open_run(g, first, last);
    }
}

impl Tracked {
    /// Drops many trackers in one `GUARDS` hold, coalescing `VirtualProtect`
    /// calls across adjacent freed pages via [`open_run`].
    pub(crate) fn drop_many(mut trackers: Vec<Tracked>) {
        if stripes() {
            return Self::drop_many_striped(trackers);
        }
        if trackers.is_empty() {
            return;
        }
        let mut g = guards();
        let mut free = Vec::new();
        for t in &mut trackers {
            if t.start >= t.end {
                continue;
            }
            for page in t.start / PAGE..t.end.div_ceil(PAGE) {
                if let Some(holders) = g.holders.get_mut(&page) {
                    holders.retain(|c| !Arc::ptr_eq(c, &t.changed));
                    if holders.is_empty() {
                        g.holders.remove(&page);
                        free.push(page);
                    }
                }
            }
            t.start = 0;
            t.end = 0;
        }
        if !free.is_empty() {
            free.sort_unstable();
            free.dedup();
            for &page in &free {
                if g.open.remove(&page).is_some() {
                    OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                }
            }
            open_free_pages(&mut g, &free);
        }
        drop(g);
        drop(trackers);
    }
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        if stripes() {
            return self.drop_striped();
        }
        if self.start >= self.end {
            return;
        }
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        for &page in &free {
            if g.open.remove(&page).is_some() {
                OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
            }
        }
        // `VICTORY_WATCH_BATCHES`: neighbours get
        // write access back in one protection call.
        if batches() {
            open_free_pages(&mut g, &free);
            return;
        }
        for page in free {
            let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
            if !watched_elsewhere {
                g.vetted.remove(&page);
                open(&mut g, page);
                // Nobody's any more: what is there next is not known open.
                forget_opened(page, page + 1);
            }
        }
    }
}

/// mac: `VICTORY_HOT_OPEN=<k>` (off unless set; `k` from 2 to 64): a page a
/// tracker found changed at `k` takes in a row (the title writes it every
/// time) is left unguarded at the take, and every tracker holding it keeps
/// it changed: copied at each take, with no protection call and no write
/// fault (`crate::hot_pages` counted what that saves and costs). Not a page
/// shaders may write (armed) or one with a write under way; after
/// [`RECHECK`] takes it is guarded again, to see whether the title still
/// writes it. A page shown at other addresses may be
/// left open too, with them, and takes made together count a page's streak
/// by frames ([`Tracked::streak_recent_at`]). Where the variable is unset,
/// the launcher decides.
fn hot_open() -> Option<u32> {
    #[cfg(test)]
    if let k @ 2.. = tests::HOT_OPEN.with(std::cell::Cell::get) {
        return Some(k);
    }
    static K: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        let k = hot_open_rule(std::env::var("VICTORY_HOT_OPEN").ok().as_deref());
        if let Some(k) = k {
            tracing::info!(
                k,
                "VICTORY_HOT_OPEN: pages found changed at k takes in a row are left unguarded and copied at each take"
            );
        }
        k
    })
}

/// `VICTORY_HOT_OPEN`'s rule: a streak from 2 to 64, else off.
fn hot_open_rule(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok().filter(|k| (2..=64).contains(k))
}

/// Takes of an open page after which it is guarded again.
const RECHECK: u32 = 64;

/// Pages open now, and since the last frame line pages opened and closed
/// and takes of open pages.
static OPEN_PAGES: AtomicU64 = AtomicU64::new(0);
static OPEN_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Tracked {
    /// The tracker's streaks for a take of pages `[first, last)` that found
    /// `changed` (sorted) changed: those not found changed end, the others
    /// grow. The pages whose streak reached `k`.
    fn streak(&self, first: usize, last: usize, changed: &[usize], k: u32) -> Vec<usize> {
        let frame = crate::frame::current();
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        let ended: Vec<usize> = streaks
            .range(first..last)
            .map(|(&p, _)| p)
            .filter(|p| changed.binary_search(p).is_err())
            .collect();
        for p in ended {
            streaks.remove(&p);
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((frame, 0));
            entry.0 = frame;
            entry.1 = entry.1.saturating_add(1);
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }

    /// Frame-windowed streak for `take_many` (textures): only counts writes
    /// across distinct consecutive frames (`frame == last_frame + 1`), ignoring
    /// intra-frame streaming bursts (`frame == last_frame`) and resetting on
    /// any clean-frame gap (`frame > last_frame + 1`). This opens genuinely
    /// hot per-frame dynamic pages while keeping cold streaming pages guarded.
    fn streak_recent_at(&self, changed: &[usize], k: u32, frame: u64) -> Vec<usize> {
        if changed.is_empty() {
            return Vec::new();
        }
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        if streaks.len() > 16 {
            streaks.retain(|_, (last, _)| frame <= last.saturating_add(4));
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((u64::MAX, 0));
            if entry.0 == u64::MAX || frame > entry.0.saturating_add(1) {
                if entry.0 != u64::MAX && frame <= entry.0.saturating_add(4) {
                    TM_DIAG[11].fetch_add(1, Ordering::Relaxed);
                } else {
                    TM_DIAG[12].fetch_add(1, Ordering::Relaxed);
                }
                *entry = (frame, 1);
            } else if frame == entry.0.saturating_add(1) {
                TM_DIAG[10].fetch_add(1, Ordering::Relaxed);
                entry.0 = frame;
                entry.1 = entry.1.saturating_add(1);
            }
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }
}

/// Of the pages `whole` a take is about to guard, those left open are
/// taken out: pages open already (until [`RECHECK`] takes), and the
/// tracker's `hot` ones that may be, which open now: returned, for the
/// caller to mark changed in every tracker holding them once it lets go of
/// its own tracker's lock.
fn keep_open(g: &mut Guards, whole: &mut Vec<usize>, hot: &[usize]) -> Vec<usize> {
    let mut opening = Vec::new();
    let mut closing = Vec::new();
    let mut alias_pages_to_open = Vec::new();
    whole.retain(|&p| {
        if let Some(takes) = g.open.get(&p) {
            let next = takes.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            if next >= RECHECK {
                closing.push(p);
                return true;
            }
            return false;
        }
        let page_ok = |q: usize| {
            !g.busy.iter().any(|&(a, b)| (a..b).contains(&q))
                && g.holders.get(&q).is_none_or(|hs| {
                    // Not a descriptor heap's page
                    // (synced 25 to 40 times a frame: left open, its 2,048
                    // slots are read again at every submission), nor one
                    // more than 64 trackers hold.
                    hs.len() <= 64
                        && hs.iter().all(|c| {
                            c.5 != crate::nmt_pages::Kind::Heap && !c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q)
                        })
                })
        };
        let eligible = hot.binary_search(&p).is_ok()
            && g.holders.contains_key(&p)
            && page_ok(p)
            && g.alias_of.get(&p).is_none_or(|others| others.iter().all(|&a| page_ok(a)));
        if eligible {
            opening.push(p);
            if let Some(others) = g.alias_of.get(&p) {
                for &a in others {
                    alias_pages_to_open.push(a);
                }
            }
        }
        !eligible
    });
    for p in closing {
        close(g, p);
    }
    let mut extra_open = Vec::new();
    for a in alias_pages_to_open {
        open(g, a);
        if g.holders.contains_key(&a) && !g.open.contains_key(&a) {
            extra_open.push(a);
        }
    }
    for &p in &opening {
        open(g, p);
        if g.open.insert(p, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    for a in extra_open {
        if g.open.insert(a, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        opening.push(a);
    }
    opening
}

/// An open page (and any open aliases sharing its physical page) is guarded
/// again at its next take: no longer open, and its streaks start again (it
/// stays changed in every tracker holding it).
fn close(g: &mut Guards, page: usize) {
    if g.open.remove(&page).is_none() {
        return;
    }
    OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
    OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    for c in g.holders.get(&page).into_iter().flatten() {
        c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&page);
    }
    let open_aliases: Vec<usize> = g
        .alias_of
        .get(&page)
        .into_iter()
        .flatten()
        .copied()
        .filter(|a| g.open.contains_key(a))
        .collect();
    for a in open_aliases {
        if g.open.remove(&a).is_some() {
            OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
            OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            for c in g.holders.get(&a).into_iter().flatten() {
                c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&a);
            }
        }
    }
}

/// The frame line's part for `VICTORY_HOT_OPEN` (`frames` since the last
/// one), empty without it.
fn open_line(frames: f64) -> String {
    if hot_open().is_none() {
        return String::new();
    }
    let [opened, closed, takes] = OPEN_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "; hot pages left open (VICTORY_HOT_OPEN): {} now, {opened:.0} opened, {closed:.0} guarded again, {takes:.0} takes of open pages a frame",
        OPEN_PAGES.load(Ordering::Relaxed)
    )
}

/// mac: `VICTORY_WATCH_SUBPAGES=1` (off by default). A tracker's bytes
/// seldom fill the 64 KiB blocks they lie in, and the title keeps objects
/// of its own beside them (flags, reference counts): in the game some 250
/// writes a frame stopped on blocks guarded for a texture's bytes at
/// another address, each an exception, a wait for the guard lock, the block
/// opened and every tracker marked changed, and the block guarded again at
/// the next take. With the switch a write fault on a 4 KiB page of a
/// guarded block that no tracker's bytes lie on, through any address that
/// shows the block, gives that page alone write access back: nothing is
/// marked, the block stays guarded where bytes are tracked, and the next
/// write to that page stops nowhere. Only where every tracker of the block
/// is of the texture kind and none is armed there. A tracker made later on
/// such a page guards it again, as does a new address for the block; a
/// block opened or guarded whole starts with none.
fn subpages() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::SUBPAGES.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WATCH_SUBPAGES");
        if on {
            tracing::info!(
                "VICTORY_WATCH_SUBPAGES=1: a write to a 4 KiB page of a guarded block that no tracker's bytes lie on opens that page alone"
            );
        }
        on
    })
}

/// The unit [`subpages`] opens: the x86 page.
const SUB: usize = 4 << 10;

/// Since the last line: write faults that opened one 4 KiB page, and 4 KiB
/// pages guarded again for a new tracker or a new address.
static SUB_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The 4 KiB pages of block `block` that bytes `[lo, hi)` lie on, a bit each.
fn sub_mask(block: usize, lo: usize, hi: usize) -> u16 {
    let (a, b) = (lo.max(block * PAGE), hi.min((block + 1) * PAGE));
    if a >= b {
        return 0;
    }
    let (first, last) = ((a - block * PAGE) / SUB, (b - 1 - block * PAGE) / SUB);
    (((1u32 << (last + 1)) - 1) & !((1u32 << first) - 1)) as u16
}

/// The 4 KiB pages of `block` that trackers' bytes lie on, through every
/// address that shows it. `None` where the rule does not hold: nothing
/// holds the block anywhere, or a tracker that does is not of the texture
/// kind or is armed there. No allocation (the write-fault handler asks).
fn tracked_subs(g: &Guards, block: usize) -> Option<u16> {
    let mut mask = 0u16;
    let mut held = false;
    for q in std::iter::once(block).chain(g.alias_of.get(&block).into_iter().flatten().copied()) {
        for c in g.holders.get(&q).into_iter().flatten() {
            if c.5 != crate::nmt_pages::Kind::Texture || c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q) {
                return None;
            }
            held = true;
            mask |= sub_mask(q, c.6.0, c.6.1);
        }
    }
    held.then_some(mask)
}

/// A write fault at `at`: the bit of its 4 KiB page if that is one of a
/// guarded block that no tracker's bytes lie on ([`tracked_subs`]), so that
/// it may have write access back alone. No allocation.
fn sub_to_open(g: &Guards, at: usize) -> Option<u16> {
    let block = at / PAGE;
    if !g.protected.contains(&block) || g.busy.iter().any(|&(a, b)| (a..b).contains(&block)) {
        return None;
    }
    let bit = 1u16 << ((at % PAGE) / SUB);
    (tracked_subs(g, block)? & bit == 0).then_some(bit)
}

/// A write fault at `at`: if its 4 KiB page is one of a guarded block that
/// no tracker's bytes lie on ([`sub_to_open`]), the page gets write access
/// back and the block stays guarded. True if it did.
fn open_sub(g: &mut Guards, at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let block = at / PAGE;
    let Some(bit) = sub_to_open(g, at) else {
        return false;
    };
    let mut old = 0;
    // SAFETY: a page of a block we made read-only.
    if !timed_protect(|| unsafe { VirtualProtect((at / SUB * SUB) as *const _, SUB, PAGE_READWRITE, &mut old) } != 0) {
        return false;
    }
    *g.exempt.entry(block).or_default() |= bit;
    SUB_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    true
}

/// The 4 KiB pages `mask` of block `block`, and of every address that
/// shows it, that [`open_sub`] opened are guarded again.
fn guard_subs(g: &mut Guards, block: usize, mask: u16) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let others: Vec<usize> = g.alias_of.get(&block).cloned().unwrap_or_default();
    for q in std::iter::once(block).chain(others) {
        let Some(open) = g.exempt.get_mut(&q) else {
            continue;
        };
        let again = *open & mask;
        *open &= !mask;
        if *open == 0 {
            g.exempt.remove(&q);
        }
        for i in (0..PAGE / SUB).filter(|i| again & (1 << i) != 0) {
            let mut old = 0;
            // SAFETY: a page of a block we made read-only, opened by `open_sub`.
            timed_protect(|| unsafe { VirtualProtect((q * PAGE + i * SUB) as *const _, SUB, PAGE_READONLY, &mut old) } != 0);
            SUB_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// mac: the line of `VICTORY_WATCH_SUBPAGES` for the last `frames` frames;
/// `None` without the switch.
pub(crate) fn subpages_line(frames: f64) -> Option<String> {
    if !subpages() {
        return None;
    }
    let [opened, again] = SUB_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let now = guards_read().exempt.len();
    Some(format!(
        "guarded blocks' pages (VICTORY_WATCH_SUBPAGES): {opened:.1} write faults a frame opened one 4 KiB page no tracker's bytes lie on, \
         {again:.1} such pages a frame guarded again for a new tracker or address; {now} guarded blocks have such pages now"
    ))
}

/// Gives write access back to page `page` if we guarded it.
fn open(g: &mut Guards, page: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !g.protected.remove(&page) {
        return false;
    }
    g.exempt.remove(&page);
    let mut old = 0;
    // SAFETY: a block we made read-only (failing harmlessly if it is gone).
    timed_protect(|| unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, 1);
    true
}

/// [`open`] of the guarded pages `[first, last)`, all in `protected`.
fn open_run(g: &mut Guards, first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if last - first == 1 {
        open(g, first);
        return;
    }
    let mut old = 0;
    // SAFETY: blocks we made read-only.
    if !timed_protect(|| unsafe { VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old) } != 0) {
        for page in first..last {
            open(g, page);
        }
        return;
    }
    for page in first..last {
        g.protected.remove(&page);
        g.exempt.remove(&page);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
}

/// `VICTORY_WATCH_TAKE_MANY=1` (off unless set). The
/// textures a frame looks at are taken together ([`Tracked::take_many`]): the
/// pages all of them changed are guarded in holds of the guard lock of 128
/// pages at most, a page several textures lie on once and neighbours in one
/// protection call, where each texture took the lock for itself
/// (`metal::texture::refresh_viewed`). With `VICTORY_NMT_COPIES=locks` what
/// Windows says of the pages not guarded yet is asked before the lock is
/// taken for writing, and a hold whose pages are all guarded takes it shared.
pub(crate) fn takes_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WATCH_TAKE_MANY");
        if on {
            tracing::info!("VICTORY_WATCH_TAKE_MANY=1: the textures a frame looks at are taken in shared holds of the guard lock");
        }
        on
    })
}

/// `VICTORY_WATCH_STRIPES`: whether the trackers of
/// textures seen for the first time are made together ([`track_many`]).
pub(crate) fn tracks_together() -> bool {
    stripes()
}

/// `VICTORY_WATCH_BATCHES=1` (off unless set). More
/// of the guard lock's work in batches: the textures bound in the middle of
/// a frame are taken together too (`metal::texture::refresh_untried`, as
/// `VICTORY_WATCH_TAKE_MANY` does for a frame's), with holds of 32 pages at
/// most; the trackers of textures no longer looked at are let go in one hold
/// ([`Tracked::drop_many`]); and the pages a tracker's end frees get write
/// access back in runs, one protection call for neighbours.
pub(crate) fn batches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WATCH_BATCHES");
        if on {
            tracing::info!("VICTORY_WATCH_BATCHES=1: trackers are let go in one hold of the guard lock and freed pages opened in runs");
        }
        on
    })
}

/// Queries Windows for the runtime region ends of `unknown` (sorted, deduped
/// page numbers) outside `GUARDS` so `protect_asked` and `guard_aliases` do
/// not stall write faults on `VirtualQuery` / `GetWriteWatch` calls.
fn ask_outside(unknown: &[usize]) -> Vec<(usize, Option<usize>)> {
    if unknown.is_empty() {
        return Vec::new();
    }
    let mut run_ends = vec![0; unknown.len()];
    for i in (0..unknown.len()).rev() {
        run_ends[i] = match unknown.get(i + 1) {
            Some(&next) if next == unknown[i] + 1 => run_ends[i + 1],
            _ => unknown[i] + 1,
        };
    }
    let mut regions = RuntimeRegions::default();
    unknown.iter().zip(run_ends).map(|(&p, end)| (p, regions.region(p, end))).collect()
}

/// The byte runs of `pages` (sorted page numbers) cut to `[from, to)`:
/// those to copy, and those on `unmapped` pages (sorted; nothing mapped: zeros).
fn split_runs(pages: &[usize], from: usize, to: usize, unmapped: &[usize]) -> (Runs, Runs) {
    let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
    for &p in pages {
        let (a, b) = ((p * PAGE).max(from), ((p + 1) * PAGE).min(to));
        let runs = if !unmapped.is_empty() && unmapped.binary_search(&p).is_ok() { &mut zero } else { &mut copy };
        match runs.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => runs.push((a, b)),
        }
    }
    (copy, zero)
}

/// mac (`VICTORY_NMT_COPIES=count`): of the pages a take guarded (page
/// numbers, in order), those in aliased memory, counted by runs of
/// consecutive pages (asked outside the guard lock: the aliased copies'
/// registry has a lock of its own).
fn count_aliased(taken: &[usize]) {
    let mut i = 0;
    while i < taken.len() {
        let mut j = i + 1;
        while j < taken.len() && taken[j] == taken[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (taken[i], taken[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            let n = (first..last)
                .filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64))
                .count();
            crate::nmt_copies::add(crate::nmt_copies::C::AliasedPages, n as u64);
        }
        i = j;
    }
}

/// mac (`VICTORY_NMT_PAGES`): of `pages` (page numbers, in order), how many
/// are in zero-copy memory ([`zero_copy_pages`]).
fn aliased_pages(pages: &[usize]) -> u64 {
    zero_copy_pages(pages).len() as u64
}

/// mac (`VICTORY_NMT_PAGES`): those of `pages` (page numbers, in order) in
/// zero-copy memory, in order, asked by runs of consecutive pages outside
/// the guard lock (the aliased copies' registry has a lock of its own).
fn zero_copy_pages(pages: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (pages[i], pages[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            out.extend(
                (first..last).filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64)),
            );
        }
        i = j;
    }
    out
}

/// mac (`VICTORY_NMT_PAGES`): a write fault opened the guarded page `page`
/// (under the guard lock): counted by the kinds of tracker holding it at
/// that address, whether it is zero-copy memory (asked without waiting: the
/// handler never waits for another lock) and whether it is shown at more
/// than `MANY_VIEWS` addresses. No allocation.
fn count_fault(g: &Guards, page: usize) {
    if !crate::nmt_pages::counting() {
        return;
    }
    let kinds = g.holders.get(&page).into_iter().flatten().fold(0u8, |k, c| k | (1 << c.5 as u8));
    let many = g.alias_of.get(&page).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
    let aliased = crate::shadow::try_aliased_overlap((page * PAGE) as u64, ((page + 1) * PAGE) as u64);
    crate::nmt_pages::faulted(kinds, aliased, many);
}

/// mac (`VICTORY_NMT_PAGES`'s line): pages guarded now and pages held by a
/// tracker, if the guard lock is free (never waited for).
pub(crate) fn guarded_now() -> crate::nmt_pages::Now {
    let g = GUARDS.try_read().ok()?;
    Some((g.protected.len(), g.holders.len()))
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// Requeues the tracked pages returned by `take` when their copy could
    /// not be staged. Writes since the take stay in the set too.
    pub(crate) fn retry(&self, taken: &[(usize, usize)]) {
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in taken {
            changed.extend(from / PAGE..to.div_ceil(PAGE));
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        if stripes() {
            return self.take_split_striped(from, to);
        }
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        // mac: `VICTORY_HOT_PAGES` (one load without it).
        crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
        // mac: `VICTORY_HOT_OPEN`: the pages this tracker found changed at
        // its last `k` takes and this one.
        // (never a descriptor heap's).
        let hot = if self.changed.5 == crate::nmt_pages::Kind::Heap {
            Vec::new()
        } else {
            hot_open().map(|k| self.streak(from / PAGE, to.div_ceil(PAGE), &pages, k)).unwrap_or_default()
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // `VICTORY_NMT_PAGES=copies`: a host copy's pages
        // in zero-copy memory that shaders may not write stay changed,
        // unguarded, and are copied at every take.
        if self.changed.3 && crate::nmt_pages::copies() {
            self.keep_zero_copy_open(&mut whole);
        }
        // `VICTORY_NMT_COPIES=locks`: taken with the guard
        // lock shared if nothing is to be guarded (all pages already guarded
        // or hot-open), else what Windows says of the pages to guard, asked
        // before the lock is taken for writing.
        let hot_k = hot_open();
        let asked = if crate::nmt_copies::locks() {
            match self.take_guarded(&whole, hot_k.is_some()) {
                Ok(()) => return split_runs(&pages, from, to, &[]),
                Err(asked) => asked,
            }
        } else {
            Vec::new()
        };
        // Every address showing the same pages is guarded too. A write in
        // between marks them changed again; the copy, made after, has it.
        #[cfg(feature = "diagnostics")]
        let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
        // mac: counted, and with `VICTORY_NMT_COPIES` timed (`crate::nmt_copies`).
        let counting = crate::nmt_copies::counting();
        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
        let asked_at = counting.then(std::time::Instant::now);
        let mut g = guards();
        let held_at = asked_at.map(|at| {
            crate::nmt_copies::add(crate::nmt_copies::C::WaitedUs, at.elapsed().as_micros() as u64);
            std::time::Instant::now()
        });
        // (Before this tracker's own lock: the armed check takes its
        // saved bytes' lock.) `VICTORY_NMT_PAGES=views`: pages shown at many
        // addresses stay changed, unguarded, and so do their other mappings.
        if crate::nmt_pages::views() {
            let (rest, kept) = self.split_many_views(&g, &whole);
            whole = rest;
            crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
        }
        // mac: `VICTORY_HOT_OPEN`: pages kept open stay changed, unguarded
        // (run before `aliases` / `guard_aliases` so open pages and their
        // aliases are never guarded and immediately faulted again).
        let opening = if hot_k.is_some() { keep_open(&mut g, &mut whole, &hot) } else { Vec::new() };
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        drop(waited);
        #[cfg(feature = "diagnostics")]
        let aliasing = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
        let others = aliases(&g, &whole);
        let unguarded = guard_aliases(&mut g, &others, &asked);
        #[cfg(feature = "diagnostics")]
        drop(aliasing);
        whole.retain(|p| !unguarded.contains(p));
        let mut unmapped = Vec::new();
        // mac: the pages not guarded yet, for the count of those this take
        // guards (`VICTORY_NMT_PAGES`).
        let pages_counting = crate::nmt_pages::counting();
        let open_before: Vec<usize> =
            if pages_counting { whole.iter().copied().filter(|p| !g.protected.contains(p)).collect() } else { Vec::new() };
        let taken = protect_asked(&mut g, &whole, &mut unmapped, &asked);
        let newly: Vec<usize> = open_before.into_iter().filter(|p| g.protected.contains(p)).collect();
        for &page in &taken {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
        drop(changed);
        // Pages opened now are changed in every tracker holding them (this
        // one's lock is free again), until they are closed: none of them
        // would see a write now.
        for p in opening {
            mark_changed(&mut g, p, p + 1, false);
        }
        drop(g);
        if let Some(at) = held_at {
            crate::nmt_copies::add(crate::nmt_copies::C::HeldUs, at.elapsed().as_micros() as u64);
            count_aliased(&taken);
        }
        if pages_counting && !newly.is_empty() {
            crate::nmt_pages::guarded(self.changed.5, newly.len() as u64, aliased_pages(&newly));
        }
        split_runs(&pages, from, to, &unmapped)
    }

    /// mac (`VICTORY_PREP_FLUSH`, `crate::prep_cut`): [`Tracked::take_split`]
    /// of many ranges of many trackers at once (`reqs`: tracker, from, to),
    /// in that order: the whole pages all of them take are guarded in one
    /// hold of the guard lock (every `HOLD_PAGES` pages at most), joined
    /// into runs across trackers, so that a page several copies hold is
    /// guarded once and pages next to each other of different copies in one
    /// protection call; each tracker then lets go of the pages that were
    /// guarded, as its own take would. The copies are made after, outside
    /// the lock: a write in between faults and marks them again, as one
    /// between a take and its copy always did.
    ///
    /// `VICTORY_NMT_PAGES=copies|views` leave pages
    /// unguarded per request as in [`Tracked::take_split`] (the takes were
    /// not made together while either was set); its `count` line does not
    /// count the pages guarded here.
    pub(crate) fn take_many(reqs: &[(&Tracked, usize, usize)]) -> Vec<(Runs, Runs)> {
        if stripes() {
            return Self::take_many_striped(reqs);
        }
        // Pages guarded in one hold at most: a title thread's write fault
        // waits for the hold (128 with the takes it
        // sends here, `VICTORY_WATCH_TAKE_MANY`; 32 with
        // `VICTORY_WATCH_BATCHES`).
        let hold_pages: usize = if batches() {
            32
        } else if takes_together() {
            128
        } else {
            1024
        };
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(reqs.len());
        let hot_k = hot_open();
        let frame = crate::frame::current();
        // Per request: its range in its tracker, its changed pages, the whole
        // pages of them to guard, and pages written across `k` consecutive
        // distinct frames (`streak_recent_at`, so cold streaming bursts stay
        // guarded while genuinely per-frame dynamic pages open).
        let mut asked: Vec<(usize, usize, Vec<usize>, Vec<usize>, Vec<usize>)> = Vec::with_capacity(reqs.len());
        for &(t, from, to) in reqs {
            let (from, to) = (from.max(t.start), to.min(t.end));
            if from >= to {
                asked.push((from, to, Vec::new(), Vec::new(), Vec::new()));
                continue;
            }
            let pages: Vec<usize> = {
                let changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
            };
            crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
            let hot = match hot_k {
                Some(k) if t.changed.5 != crate::nmt_pages::Kind::Heap => t.streak_recent_at(&pages, k, frame),
                _ => Vec::new(),
            };
            let mut whole: Vec<usize> = pages
                .iter()
                .copied()
                .filter(|&p| (p * PAGE).max(t.start) >= from && ((p + 1) * PAGE).min(t.end) <= to)
                .collect();
            // `VICTORY_NMT_PAGES`, as in `take_split`: pages left unguarded
            // for this tracker stay in its changed set and are copied again.
            if t.changed.3 && crate::nmt_pages::copies() {
                t.keep_zero_copy_open(&mut whole);
            }
            asked.push((from, to, pages, whole, hot));
        }
        // `VICTORY_NMT_PAGES=views` is looked up
        // under one shared hold of the guard lock for all the requests.
        if crate::nmt_pages::views() && asked.iter().any(|a| !a.3.is_empty()) {
            let g = guards_read();
            let mut kept_total = 0u64;
            for (k, a) in asked.iter_mut().enumerate() {
                if !a.3.is_empty() {
                    let (rest, kept) = reqs[k].0.split_many_views(&g, &a.3);
                    a.3 = rest;
                    kept_total += kept;
                }
            }
            if kept_total > 0 {
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept_total);
            }
        }
        let mut unmapped: Vec<usize> = Vec::new();
        let use_locks = crate::nmt_copies::locks();
        let vetted = vetted_pages();
        let mut i = 0;
        while i < reqs.len() {
            // The requests of this hold.
            let first = i;
            let mut pages = 0;
            while i < reqs.len() && (i == first || pages + asked[i].3.len() <= hold_pages) {
                pages += asked[i].3.len();
                i += 1;
            }
            let mut all: Vec<usize> = asked[first..i].iter().flat_map(|a| a.3.iter().copied()).collect();
            if all.is_empty() {
                continue;
            }
            crate::prep_cut::add(crate::prep_cut::C::PagesAsked, all.len() as u64);
            all.sort_unstable();
            all.dedup();
            crate::prep_cut::add(crate::prep_cut::C::PagesJoined, all.len() as u64);
            let all_hot: Vec<usize> = if hot_k.is_some() {
                let mut h: Vec<usize> = asked[first..i].iter().flat_map(|a| a.4.iter().copied()).collect();
                h.sort_unstable();
                h.dedup();
                h
            } else {
                Vec::new()
            };
            let pre_asked = if use_locks {
                let mut unknown: Vec<usize> = {
                    let g = guards_read();
                    let guarded = |p: &usize| g.protected.contains(p);
                    let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                    let stays_open = |p: &usize| {
                        hot_k.is_some() && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
                    };
                    let mut read_taken: Vec<usize> = Vec::new();
                    let mut need_write: Vec<usize> = Vec::new();
                    if !OPENED.load(Ordering::Acquire) {
                        for &p in &all {
                            if stays_open(&p) {
                                if let Some(takes) = g.open.get(&p) {
                                    takes.fetch_add(1, Ordering::Relaxed);
                                    OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                                }
                            } else if all_hot.binary_search(&p).is_err()
                                && guarded(&p)
                                && !busy(&p)
                                && g.alias_of.get(&p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a)))
                            {
                                read_taken.push(p);
                            } else {
                                need_write.push(p);
                            }
                        }
                    } else {
                        need_write.extend_from_slice(&all);
                    }
                    if !read_taken.is_empty() {
                        debug_assert!(read_taken.is_sorted());
                        for (k, (_, _, _, whole, _)) in asked.iter().enumerate().take(i).skip(first) {
                            if whole.is_empty() || !whole.iter().any(|p| read_taken.binary_search(p).is_ok()) {
                                continue;
                            }
                            let t = reqs[k].0;
                            let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                            for &page in whole {
                                if read_taken.binary_search(&page).is_ok() {
                                    changed.remove(&page);
                                    t.changed.taken(page);
                                }
                            }
                            set_dirty(t.changed.2, !changed.is_empty());
                        }
                    }
                    if need_write.is_empty() {
                        crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                        continue;
                    }
                    all = need_write;
                    let need_ask = |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
                    all.iter()
                        .copied()
                        .filter(|p| !stays_open(p))
                        .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                        .filter(need_ask)
                        .collect()
                };
                crate::nmt_copies::add(crate::nmt_copies::C::SentOn, 1);
                unknown.sort_unstable();
                unknown.dedup();
                crate::nmt_copies::add(crate::nmt_copies::C::AskedOutside, unknown.len() as u64);
                ask_outside(&unknown)
            } else {
                Vec::new()
            };
            crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
            crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
            let mut g = guards();
            let opening = if hot_k.is_some() { keep_open(&mut g, &mut all, &all_hot) } else { Vec::new() };
            let others = aliases(&g, &all);
            let unguarded = guard_aliases(&mut g, &others, &pre_asked);
            all.retain(|p| !unguarded.contains(p));
            let taken = protect_asked(&mut g, &all, &mut unmapped, &pre_asked);
            // `protect_asked` goes through the pages in order.
            debug_assert!(taken.is_sorted());
            if !taken.is_empty() {
                for (k, (_, _, _, whole, _)) in asked.iter().enumerate().take(i).skip(first) {
                    if whole.is_empty() || !whole.iter().any(|p| taken.binary_search(p).is_ok()) {
                        continue;
                    }
                    let t = reqs[k].0;
                    let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    for page in whole.iter().copied().filter(|p| taken.binary_search(p).is_ok()) {
                        changed.remove(&page);
                        t.changed.taken(page);
                    }
                    set_dirty(t.changed.2, !changed.is_empty());
                }
            }
            for p in opening {
                mark_changed(&mut g, p, p + 1, false);
            }
            drop(g);
            if crate::nmt_copies::counting() {
                count_aliased(&taken);
            }
        }
        unmapped.sort_unstable();
        for (from, to, pages, whole, _) in asked {
            let mine: Vec<usize> = whole.into_iter().filter(|p| unmapped.binary_search(p).is_ok()).collect();
            out.push(split_runs(&pages, from, to, &mine));
        }
        out
    }

    /// Untracked or in-place blocks stay dirty
    /// (`VICTORY_NMT_PAGES=copies`): of the whole pages `whole` (sorted) a
    /// host copy's take is about to guard, those in zero-copy memory are
    /// taken out: they stay in the changed set, so this take and every one
    /// after copies them, and no guard is set for this copy's sake (another
    /// tracker holding them guards them as before, and its faults mark this
    /// copy as ever).
    ///
    /// Memory the GPU reads in place is left unguarded: here that is the
    /// aliased regions (`crate::alias`), where a lookup gets the zero-copy
    /// buffer and a host copy is the exception, so the copies' bytes stay
    /// small (the `copies` line shows them).
    ///
    /// Ours: not a page shaders may write (armed). The copy-back keeps the
    /// title's bytes of a page found changed with nothing saved, so a page
    /// left open there would lose the shaders' writes; armed before the
    /// submission's take, such a page is guarded at it, as before
    /// (`VICTORY_HOT_OPEN` keeps the same rule).
    fn keep_zero_copy_open(&self, whole: &mut Vec<usize>) {
        let zero_copy = zero_copy_pages(whole);
        if zero_copy.is_empty() {
            return;
        }
        // (No look at what is armed where nothing is.)
        let kept: Vec<usize> = if !self.changed.7.load(Ordering::Acquire) {
            zero_copy
        } else {
            let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            zero_copy.into_iter().filter(|&p| !saved.armed(p)).collect()
        };
        if kept.is_empty() {
            return;
        }
        crate::nmt_pages::add(crate::nmt_pages::C::KeptCopies, kept.len() as u64);
        whole.retain(|p| kept.binary_search(p).is_err());
    }

    /// A block shown at more than 64 addresses is not guarded
    /// (`VICTORY_NMT_PAGES=views`): of the whole pages `whole` (sorted) a
    /// take is about to guard, those shown at more than `MANY_VIEWS`
    /// addresses (the runtime's links, under the guard lock `g`) are taken
    /// out, with how many: they stay changed, so this take and every one
    /// after copies them, and neither they nor their other mappings are
    /// guarded for this tracker (a take of a page with many links guarded
    /// every one of them, and a write at any marked them all).
    ///
    /// Ours: not a page shaders may write (armed), as in
    /// [`Tracked::keep_zero_copy_open`].
    fn split_many_views(&self, g: &Guards, whole: &[usize]) -> (Vec<usize>, u64) {
        // No page has that many links (a count kept
        // as the links change, [`MANY_VIEW_PAGES`]).
        if MANY_VIEW_PAGES.load(Ordering::Acquire) == 0 {
            return (whole.to_vec(), 0);
        }
        let many = |p: &usize| g.alias_of.get(p).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
        if !whole.iter().any(many) {
            return (whole.to_vec(), 0);
        }
        let (kept, rest): (Vec<usize>, Vec<usize>) = if !self.changed.7.load(Ordering::Acquire) {
            whole.iter().partition(|&p| many(p))
        } else {
            let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            whole.iter().partition(|&p| many(p) && !saved.armed(*p))
        };
        (rest, kept.len() as u64)
    }

    /// The guard's read side (a range its sets show settled needs no write
    /// lock, and what memory a range is is asked with no lock held):
    /// [`Tracked::take_split`]
    /// of the whole pages `whole` (sorted) under the guard lock shared,
    /// where every one of them and every page showing the same memory
    /// elsewhere is guarded already (marked through another address, by
    /// shaders or by a retake, never opened) and none has a write the
    /// guards do not see under way: they leave the changed set and no
    /// protection changes. A write fault on one waits for the lock for
    /// writing, so it lands after they left, and marks them again.
    ///
    /// Otherwise `Err` with what Windows says of the pages that would be
    /// guarded ([`RuntimeRegions::region`], by page), asked now with no lock
    /// held: under it every fault and every other take waited for those
    /// questions. Their answers change only when the runtime maps or unmaps
    /// the memory, which marks the pages changed again (as for
    /// `VICTORY_VETTED_PAGES`).
    ///
    /// Ours: no blocks opened by a fault under the lock may wait to be
    /// marked ([`OPENED`]): the next writer marks them, and until then a
    /// block can look guarded that is not.
    fn take_guarded(&self, whole: &[usize], hot_on: bool) -> Result<(), Vec<(usize, Option<usize>)>> {
        use crate::nmt_copies::{C, add};
        if whole.is_empty() {
            // Only parts of pages: nothing to guard, nothing leaves the set.
            add(C::ReadTakes, 1);
            return Ok(());
        }
        let vetted = vetted_pages();
        let mut unknown: Vec<usize> = {
            let g = guards_read();
            // `VICTORY_NMT_PAGES=views`: pages shown at
            // many addresses stay changed, unguarded.
            let kept;
            let whole_owned;
            let whole = if crate::nmt_pages::views() && MANY_VIEW_PAGES.load(Ordering::Acquire) > 0 {
                let (rest, many) = self.split_many_views(&g, whole);
                kept = many;
                whole_owned = rest;
                &whole_owned[..]
            } else {
                kept = 0;
                whole
            };
            let guarded = |p: &usize| g.protected.contains(p);
            let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
            let stays_open = |p: &usize| {
                hot_on && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
            };
            let all = !OPENED.load(Ordering::Acquire)
                && whole.iter().all(|p| {
                    stays_open(p)
                        || (guarded(p)
                            && !busy(p)
                            && g.alias_of.get(p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a))))
                });
            if all {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in whole {
                    if let Some(takes) = hot_on.then(|| g.open.get(&page)).flatten() {
                        takes.fetch_add(1, Ordering::Relaxed);
                        OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    } else {
                        changed.remove(&page);
                        self.changed.taken(page);
                    }
                }
                set_dirty(self.changed.2, !changed.is_empty());
                add(C::ReadTakes, 1);
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
                return Ok(());
            }
            let unknown = |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
            whole
                .iter()
                .copied()
                .filter(|p| !stays_open(p))
                .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                .filter(unknown)
                .collect()
        };
        add(C::SentOn, 1);
        unknown.sort_unstable();
        unknown.dedup();
        add(C::AskedOutside, unknown.len() as u64);
        Err(ask_outside(&unknown))
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        if stripes() {
            return self.taken_striped(pages);
        }
        let mut g = guards();
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        let others = aliases(&g, pages);
        let unguarded = guard_aliases(&mut g, &others, &[]);
        let pages: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|p| !unguarded.contains(p) && !g.open.contains_key(p))
            .collect();
        for page in protect(&mut g, &pages) {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// Whether no page of `[from, to)` is in the
    /// changed set, so that [`Tracked::take`] of the range would find
    /// nothing (`VICTORY_SYNC_EPOCH`, `crate::shadow::Shadow::synced`). A
    /// page leaves the set only as a take guards it (or finds nothing
    /// mapped) or [`Tracked::taken`] guards it after a copy-back, and comes
    /// back at a fault, a [`writing`] (at its start and its end), a remap, a
    /// shader write to aliased memory ([`notify_written`]) or a [`retake`].
    /// One look at the set under its lock, as `take` looks; a write racing
    /// the answer is found by the next asking, as one racing a take.
    pub(crate) fn unchanged(&self, from: usize, to: usize) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return true;
        }
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(from / PAGE..to.div_ceil(PAGE))
            .next()
            .is_none()
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        // mac: pages shaders may write are guarded again (`VICTORY_HOT_OPEN`).
        if from < to && OPEN_PAGES.load(Ordering::Relaxed) > 0 {
            let mut g = guards();
            let (p0, p1) = (from / PAGE, to.div_ceil(PAGE));
            let mut open: Vec<usize> = g.open.range(p0..p1).map(|(&p, _)| p).collect();
            for (_, others) in g.alias_of.range(p0..p1) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        open.push(a);
                    }
                }
            }
            for page in open {
                close(&mut g, page);
            }
        }
        if from < to {
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            self.changed.7.store(true, Ordering::Release);
            saved.arm(from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.armed(page) {
            saved.unarmed.insert(page);
        }
    }

    /// mac (`VICTORY_RELAY_DECLARE_ALL`): whether page `page` (a page
    /// number) has bytes saved ([`Tracked::saved`] without taking them).
    pub(crate) fn has_saved(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.contains_key(&page)
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        saved.unarmed.clear();
        saved.bytes.clear();
        self.changed.7.store(false, Ordering::Release);
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault byte.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if let Some(before) = saved.bytes.get_mut(&page) {
                let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
                before[a - page * PAGE..b - page * PAGE]
                    .copy_from_slice(&bytes[a - from..b - from]);
            }
        }
    }
}

/// Makes `pages` read-only where not already (in runs), and returns those
/// now guarded or with nothing mapped (taken either way); a page that is
/// mapped but cannot be guarded is left out (it stays changed).
fn protect(g: &mut Guards, pages: &[usize]) -> Vec<usize> {
    protect_noting(g, pages, &mut Vec::new())
}

/// [`protect`], also listing in `unmapped` the pages taken because nothing
/// is mapped there.
fn protect_noting(g: &mut Guards, pages: &[usize], unmapped_pages: &mut Vec<usize>) -> Vec<usize> {
    protect_asked(g, pages, unmapped_pages, &[])
}

/// [`protect_noting`], with `asked` (sorted by page): what Windows said of
/// some of the pages before the lock was taken
/// (`VICTORY_NMT_COPIES=locks`, [`Tracked::take_guarded`]), not asked again.
fn protect_asked(
    g: &mut Guards,
    pages: &[usize],
    unmapped_pages: &mut Vec<usize>,
    asked: &[(usize, Option<usize>)],
) -> Vec<usize> {
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        // Before it is read-only: a fault that still finds it open writes
        // while it is open, ahead of the caller's copy.
        forget_opened(from, to);
        crate::memory_kinds::guarded(from * PAGE, to - from);
        // SAFETY: title memory; only its protection changes.
        timed_protect(|| unsafe { VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0 })
    };
    let unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut taken = Vec::with_capacity(pages.len());
    let busy = |page: usize| g.busy.iter().any(|&(a, b)| (a..b).contains(&page));
    let pages: Vec<usize> = pages.iter().copied().filter(|&p| !busy(p)).collect();
    // Only the runtime's GPU memory is guarded. A tracked range can start
    // in free or reserved memory and run on into the host's own pages: in
    // one case that guarded the process heap's header, and a thread holding the
    // heap lock then faulted while another held `Guards` and allocated,
    // a deadlock. Pages left out stay changed, so they are copied whole.
    // Pages guarded already passed this check when they were guarded.
    // With each page, where its region is known to end: `VirtualProtect`
    // takes one view at a time under Wine, so a run that crossed two views
    // (the runtime's page mappings make one per page) failed and was then
    // guarded page by page, one call more than needed.
    let mut allowed = RuntimeRegions::default();
    // Asking costs up to three calls into Wine per
    // page of a physical-page view (one view a page) under this lock, which
    // The title's write faults wait for; what the answer depends on changes
    // only when the runtime maps or unmaps the memory (`VICTORY_VETTED_PAGES`).
    let vetted = vetted_pages();
    // Where the run of consecutive pages each page starts ends: a pool is
    // asked about once for the run (`VICTORY_WATCH_RUNS`).
    let mut run_ends = vec![0; pages.len()];
    for i in (0..pages.len()).rev() {
        run_ends[i] = match pages.get(i + 1) {
            Some(&next) if next == pages[i] + 1 => run_ends[i + 1],
            _ => pages[i] + 1,
        };
    }
    let (pages, ends): (Vec<usize>, Vec<usize>) = pages
        .into_iter()
        .zip(run_ends)
        .filter_map(|(p, run_end)| {
            if g.protected.contains(&p) {
                return Some((p, usize::MAX));
            }
            if vetted && let Some(&end) = g.vetted.get(&p) {
                TIMES[4].fetch_add(1, Ordering::Relaxed);
                return Some((p, end));
            }
            if let Ok(i) = asked.binary_search_by_key(&p, |&(q, _)| q) {
                return asked[i].1.map(|end| (p, end));
            }
            allowed.region(p, run_end).map(|end| (p, end))
        })
        .unzip();
    let mut i = 0;
    while i < pages.len() {
        if g.protected.contains(&pages[i]) {
            taken.push(pages[i]);
            i += 1;
            continue;
        }
        // A run of consecutive pages not guarded yet, in one region.
        let first = i;
        while i + 1 < pages.len()
            && pages[i + 1] == pages[i] + 1
            && pages[i + 1] < ends[first]
            && !g.protected.contains(&pages[i + 1])
        {
            i += 1;
        }
        let run = &pages[first..=i];
        let run_ends = &ends[first..=i];
        i += 1;
        if set(run[0], run[run.len() - 1] + 1) {
            g.protected.extend(run);
            for page in run {
                g.exempt.remove(page);
            }
            taken.extend(run);
            if vetted {
                g.vetted.extend(run.iter().copied().zip(run_ends.iter().copied()));
            }
            continue;
        }
        for (&page, &end) in run.iter().zip(run_ends) {
            if set(page, page + 1) {
                g.protected.insert(page);
                g.exempt.remove(&page);
                taken.push(page);
                if vetted {
                    g.vetted.insert(page, end);
                }
            } else if unmapped(page) {
                taken.push(page);
                unmapped_pages.push(page);
            }
        }
    }
    taken
}

/// Which pages are the runtime's GPU memory ([`runtime_memory`]), asked
/// once per memory region: a region shares its state, type and write watch.
#[derive(Default)]
struct RuntimeRegions {
    /// The last region asked about: its pages and whether it is runtime
    /// memory.
    last: Option<(usize, usize, bool)>,
}

impl RuntimeRegions {
    /// If `page` is the runtime's GPU memory, the page its region is known
    /// to end before (`usize::MAX` for a pool, whose end is not asked).
    /// `run_end`: where the run of consecutive pages asked about from `page`
    /// on ends.
    fn region(&mut self, page: usize, run_end: usize) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        if let Some((a, b, yes)) = self.last
            && (a..b).contains(&page)
        {
            return yes.then_some(b);
        }
        if let Some(res_end) = metal_physical_reservation_end(page * PAGE) {
            let b = (res_end / PAGE).max(page + 1);
            self.last = Some((page, b, true));
            return Some(b);
        }
        // mac: one lookup for the whole run when one pool holds all of it
        // (`VICTORY_WATCH_RUNS=1`): the profile of 27 November counted 9.7 ms
        // a frame of `NtGetWriteWatch`, 94 % of it here, page by page, under
        // the guard lock. The range question answers as the page ones do
        // (`runtime_pages` asks it so).
        if watch_runs() && run_end > page + 1 && write_watched_range(page * PAGE, (run_end - page) * PAGE) {
            self.last = Some((page, run_end, true));
            return Some(usize::MAX);
        }
        // A pool's write watch answers with one lookup. `VirtualQuery` walks
        // Wine's page table to the region's end, under the guard lock that
        // every fault waits for.
        if write_watched(page * PAGE) {
            return Some(usize::MAX);
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return None;
        }
        // Not watched: what `runtime_memory` asks of views, from this query.
        let yes = !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        // In our pages, rounded inward so the region never claims a page it
        // only shares.
        let (a, b) = (base.div_ceil(PAGE).min(page), ((base + size) / PAGE).max(page + 1));
        self.last = Some((a, b, yes));
        yes.then_some(b)
    }
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them and marks them
/// in every tracker holding them. True if one of `[first, last)` was
/// guarded.
fn changed(g: &mut Guards, first: usize, last: usize, save: bool) -> bool {
    let guarded = g.protected.range(first..last).next().is_some();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    // Every page's bytes are saved before any is opened: once a page is
    // open, a write by another thread lands without a fault, and a save
    // after it would keep that write as the page's old bytes.
    mark_changed(g, first, last, save);
    // The pages showing the same memory elsewhere are marked, not opened:
    // nothing writes through them now, and opening them only made the next
    // take guard them again, one Wine call each (two thirds of all
    // protection changes in one world measured).
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
    open_guarded(g, first, last);
    guarded
}

/// Gives write access back to the pages of `[first, last)` we guarded.
fn open_guarded(g: &mut Guards, first: usize, last: usize) {
    let guarded: Vec<usize> = g.protected.range(first..last).copied().collect();
    // In runs: one protection change for consecutive pages (a run across
    // two views fails, and goes page by page).
    let mut i = 0;
    while i < guarded.len() {
        let mut j = i + 1;
        while j < guarded.len() && guarded[j] == guarded[j - 1] + 1 {
            j += 1;
        }
        open_run(g, guarded[i], guarded[j - 1] + 1);
        i = j;
    }
}

/// Marks `[first, last)` changed in the trackers holding its pages,
/// leaving their protection as it is. With `save`, before the write lands:
/// trackers armed for a page they had taken keep its bytes.
fn mark_changed(g: &mut Guards, first: usize, last: usize, save: bool) {
    // mac (E2c of flights): whether a tracker other than a buffer copy's
    // (a texture's staging) was marked ([`texture_marks`]).
    let mut texture = false;
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.insert(page)
            };
            // mac: by what and the kind of memory (`VICTORY_MEMORY_KINDS`).
            if first_write {
                crate::memory_kinds::marked(page * PAGE);
            }
            texture |= !c.3;
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        g.written.insert(page);
    }
    if texture {
        // After the dirty bits: a reader that sees this count sees them.
        TEXTURE_MARKS.fetch_add(1, Ordering::Release);
    }
}

/// mac: how many times a tracker other than a buffer copy's was marked
/// changed so far ([`mark_changed`], every way a write is told: faults,
/// writes we make, a landing's copy-back and tells, remaps).
static TEXTURE_MARKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac (E2c of flights, `VICTORY_FLIGHTS_WITH=alias,uploads2`):
/// [`TEXTURE_MARKS`] now. Read at an upload check and again once the
/// submission left is finished: the same count means no texture's tracker
/// was marked in between, so none of the check's textures was told of a
/// change (a texture's tracker is marked only here; a refresh of ours that
/// could not stage what it took puts it back, `Tracked::retry`, for the
/// next check, as without flights).
pub(crate) fn texture_marks() -> u64 {
    TEXTURE_MARKS.load(Ordering::Acquire)
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut g = guards();
    let written = std::mem::take(&mut g.written);
    let again = written.intersection(&g.written_before).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        if stripes() {
            self.drop_striped();
        } else {
            let mut g = guards();
            if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
                g.busy.swap_remove(i);
            }
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
            changed(&mut g, self.first, self.last, false);
        }
        // Textures with no tracker see none of it (`VICTORY_METAL_UNTRACKED_NOTICE`).
        crate::metal::texture::note_title_changed(self.first * PAGE, (self.last - self.first) * PAGE, false);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // mac: what is final there stops being so (`crate::finals`).
    crate::finals::written(at, len, crate::finals::Ended::Written);
    if stripes() {
        return striped::writing_striped(at, len);
    }
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
    changed(&mut g, first, last, true);
    Writing { first, last }
}

/// mac (`VICTORY_LANDER=verify`'s detail lines, `crate::host::lander`): what
/// the guards hold of page `page` (a page number): read-only, a write the
/// guards do not see under way, left open (`VICTORY_HOT_OPEN`), the trackers
/// holding it, the pages known to show the same memory.
pub(crate) fn page_state(page: usize) -> (bool, bool, bool, usize, usize) {
    let g = guards_read();
    (
        g.protected.contains(&page),
        g.busy.iter().any(|&(a, b)| (a..b).contains(&page)),
        g.open.contains_key(&page),
        g.holders.get(&page).map_or(0, Vec::len),
        g.alias_of.get(&page).map_or(0, Vec::len),
    )
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    remapped_guards(at, len);
    // Textures with no tracker see none of it (`VICTORY_METAL_UNTRACKED_NOTICE`).
    crate::metal::texture::note_title_changed(at, len, true);
}

/// The guards' share of [`title_memory_remapped`] (it returns early where nothing is tracked).
fn remapped_guards(at: usize, len: usize) {
    // mac: a final range there is looked at once more (`crate::finals`).
    crate::finals::remapped(at, len);
    if stripes() {
        return striped::title_memory_remapped_striped(at, len);
    }
    forget_opened(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // First (before the guard lock): a texture copy-back landing there now
    // is let finish, and none pending lands after (`crate::texback`).
    crate::texback::remapped(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let touches = |g: &Guards| {
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
            || g.alias_of.range(first..last).next().is_some()
            || g.vetted.range(first..last).next().is_some()
            || (OPEN_PAGES.load(Ordering::Relaxed) > 0 && g.open.range(first..last).next().is_some())
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let mut g = guards();
    if !touches(&g) {
        return;
    }
    // What it showed is gone already: nothing to keep.
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Remap);
    changed(&mut g, first, last, false);
    if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
        let open: Vec<usize> = g.open.range(first..last).map(|(&p, _)| p).collect();
        for page in open {
            close(&mut g, page);
        }
    }
    // Nor what it was: asked about again when next guarded.
    let gone: Vec<usize> = g.vetted.range(first..last).map(|(&p, _)| p).collect();
    for page in gone {
        g.vetted.remove(&page);
    }
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    // mac: under the guard lock, as [`LINKS_MADE`] (`VICTORY_FLIGHTS_FOOTPRINT`).
    if !stale.is_empty() {
        LINKS_GONE.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    // (Through the links' one place, which counts
    // the pages with many, [`MANY_VIEW_PAGES`].)
    let mut unlinked = Vec::new();
    for page in stale {
        g.remove_alias_page_into(page, &mut unlinked);
    }
}

/// Tracked pages in `[at, at + len)`, nothing marked
/// (`VICTORY_METAL_UAV_WATCH_LOG` diagnostics, `crate::uav_watch`).
pub(crate) fn tracked_pages(at: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let g = guards_read();
    g.holders.range(first..last).count()
}

/// Shaders wrote aliased title memory `[at, at + len)` (`crate::alias`):
/// every tracker holding its pages (textures' staging, heaps, other host
/// copies), and the pages showing the same memory elsewhere, sees them
/// changed. Nothing is saved (the write happened; there is no "before" to
/// keep) and no guard is opened: a GPU write does not go through the CPU's
/// page protection, so the title's own writes stay seen. Opened, as through
/// [`changed`], each run of pages cost two protection
/// calls a submission and the title's next write there a fault. Returns the
/// tracked pages marked.
pub(crate) fn notify_written(at: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    // mac: what is final there stops being so (`crate::finals`).
    crate::finals::written(at, len, crate::finals::Ended::GpuWrote);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // `VICTORY_NMT_COPIES=locks`: nothing held there is
    // found with the lock shared; held is marked with it held for writing.
    let held = |g: &Guards| {
        g.holders.range(first..last).next().is_some() || g.alias_of.range(first..last).next().is_some()
    };
    if crate::nmt_copies::locks() && !held(&*guards_read()) {
        return 0;
    }
    let mut g = guards();
    if !held(&*g) {
        return 0;
    }
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    let marked = g.holders.range(first..last).count() + others.iter().filter(|p| g.holders.contains_key(p)).count();
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Gpu);
    mark_changed(&mut g, first, last, false);
    for page in others {
        mark_changed(&mut g, page, page + 1, false);
    }
    marked
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // Marks only the trackers' own sets, under their own locks.
    let g = guards_read();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark_copies(&g, first, last);
    for page in others {
        mark_copies(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark_copies(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    if stripes() {
        striped::title_memory_aliased_striped(at, others);
        return striped::subs_after_alias(std::iter::once(at / PAGE).chain(others.iter().map(|&o| o / PAGE)).collect(), &[at / PAGE]);
    }
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    let page = at / PAGE;
    // mac: a page shown twice is guarded again (`VICTORY_HOT_OPEN`).
    for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
        if g.open.contains_key(&p) {
            close(&mut g, p);
        }
    }
    // mac: what a block's 4 KiB pages hold is asked again once another
    // address shows it (`VICTORY_WATCH_SUBPAGES`).
    if !g.exempt.is_empty() {
        for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
            guard_subs(&mut g, p, u16::MAX);
        }
    }
    for &other in others {
        for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
            if g.add_alias_link(x, y) {
                // mac: under the guard lock, so that a reader of the links
                // that saw this count saw the links before it.
                LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
    }
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if others.iter().any(|&o| g.protected.contains(&(o / PAGE)))
        && protect(&mut g, &[page]).is_empty()
    {
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
        changed(&mut g, page, page + 1, false);
    }
}

/// [`title_memory_aliased`] for every page of a
/// view the runtime mapped (`items`: an address and the addresses that show
/// its page already). With `VICTORY_WATCH_STRIPES` all are linked in one
/// hold of the guard lock and the new addresses guarded by stripe; without
/// it, one after the other as before.
pub fn title_memory_aliased_many(items: &[(usize, Vec<usize>)]) {
    if !stripes() {
        for (at, others) in items {
            title_memory_aliased(*at, others);
        }
        return;
    }
    striped::title_memory_aliased_many_striped(items);
    let linked = || items.iter().filter(|(_, others)| !others.is_empty());
    let blocks = linked().flat_map(|(at, others)| std::iter::once(at / PAGE).chain(others.iter().map(|&o| o / PAGE))).collect();
    let new: Vec<usize> = linked().map(|(at, _)| at / PAGE).collect();
    striped::subs_after_alias(blocks, &new);
}

/// Writes the guards do not see were made to the
/// 64 KiB blocks at `addresses` (DirectStorage's, through views of its own).
/// With `VICTORY_WATCH_STRIPES` the blocks are joined into runs, marked in
/// one hold of the guard lock and opened by stripe; without it each is a
/// [`writing`] that ends at once, as before.
pub fn title_memory_written_pages(addresses: &[usize]) {
    // mac: what is final there stops being so (`crate::finals`).
    for &at in addresses {
        crate::finals::written(at, PAGE, crate::finals::Ended::Written);
    }
    if stripes() {
        return striped::title_memory_written_pages_striped(addresses);
    }
    for &at in addresses {
        drop(writing(at, PAGE));
    }
}

/// Whether a page of `[at, at + len)` is shown elsewhere too, as the
/// runtime told when it mapped it (tracked or not): a write here changes
/// the bytes there. Asked at submission, by a batch of refreshes that
/// keeps what a copy into title memory cannot have changed; it takes the
/// guard lock for one lookup and allocates nothing under it.
pub(crate) fn aliased(at: usize, len: usize) -> bool {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    guards_read().alias_of.range(first..last).next().is_some()
}

/// mac: links between addresses made so far ([`title_memory_aliased`]):
/// what [`shown_elsewhere`] found is still all there is while this has not
/// moved (links that go only make it find more than there is).
static LINKS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_MADE`] now: read before [`shown_elsewhere`], it tells
/// whether a link was made after that look.
pub(crate) fn links_made() -> u64 {
    LINKS_MADE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: remappings that took links away so far ([`title_memory_remapped`]):
/// with [`LINKS_MADE`], what [`shown_elsewhere`] finds is the same while
/// neither has moved (`VICTORY_FLIGHTS_FOOTPRINT=fast` keeps it).
static LINKS_GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_GONE`] now (read as [`links_made`]).
pub(crate) fn links_gone() -> u64 {
    LINKS_GONE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: the title addresses of the pages that show a page of `ranges`
/// elsewhere, as the runtime told when it mapped them (a write there marks
/// the trackers here too, [`notify_written`]): pushed to `out`, once per
/// page of a range. One take of the guard lock (`crate::host::unwaited::
/// flights`, for the submission left to the GPU).
pub(crate) fn shown_elsewhere(ranges: impl Iterator<Item = (usize, usize)>, out: &mut Vec<usize>) {
    let g = guards_read();
    if g.alias_of.is_empty() {
        return;
    }
    for (from, to) in ranges {
        for (_, others) in g.alias_of.range(from / PAGE..to.div_ceil(PAGE)) {
            out.extend(others.iter().map(|&o| o * PAGE));
        }
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // mac: the sampler leaves a thread alone while it takes exceptions
        // (`crate::profile::excepted`; one load without `VICTORY_PROFILE`).
        crate::profile::excepted();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        // mac: by kind and by the instruction that took it
        // (`VICTORY_METAL_EXCEPTIONS`; one load without it).
        if crate::exception_sites::on() {
            use crate::exception_sites::Kind;
            let violation = r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS && r.NumberParameters >= 2;
            let kind = match violation {
                true if r.ExceptionInformation[0] == WRITE => Kind::Write,
                true => Kind::Access,
                false => Kind::Other,
            };
            crate::exception_sites::note(kind, r.ExceptionCode as u32, r.ExceptionAddress as usize);
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            fault(3);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // Another thread's fault opened the block
        // while this one was on its way here; every tracker is marked and
        // write access is back, so there is nothing to do and no lock to
        // wait for (`VICTORY_OPENED_FAULTS`).
        if opened(at / PAGE) {
            let again = FOUND_OPEN.with(|f| {
                let (last, n) = f.get();
                let n = if last == at { n.saturating_add(1) } else { 1 };
                f.set((at, n));
                n
            });
            if again <= 3 {
                fault(4);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        FOUND_OPEN.with(|f| f.set((0, 0)));
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        if HOLDING_DEPTH.with(|d| d.get() > 0) {
            if read_only(at) {
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
                open_under_lock(at / PAGE);
                fault(0);
                crate::memory_kinds::faulted(at);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // A stripe's holder may fault on a
            // block of another stripe that its own holder has just opened.
            if stripes() && writable(at) {
                fault(1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            fault(2);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // `VICTORY_WATCH_STRIPES`: under the
        // block's stripe, the guard lock only for the look at the tables.
        if stripes() {
            return striped::fault_striped(at, r.ExceptionAddress as usize);
        }
        IN_FAULT.with(|f| f.set(true));
        let mut g = guards();
        IN_FAULT.with(|f| f.set(false));
        // mac: a write to a part of a guarded block no tracker's bytes lie
        // on opens that 4 KiB page alone (`VICTORY_WATCH_SUBPAGES`).
        if subpages() && open_sub(&mut g, at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
        let opened = changed(&mut g, at / PAGE, at / PAGE + 1, true);
        drop(why);
        if opened {
            fault(0);
            crate::hot_pages::faulted(at / PAGE);
            // mac: by the kind of memory (`VICTORY_MEMORY_KINDS`; one load without it).
            crate::memory_kinds::faulted(at);
            // mac: by what holds the page (`VICTORY_NMT_PAGES`; one load without it).
            count_fault(&g, at / PAGE);
            fault_sites(&g, at);
            // Every tracker holding it is marked: other threads' faults on
            // it need no lock.
            note_opened(at / PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // mac: who wrote a block of the title's view heap last
            // (`VICTORY_HEAP_REPORTS`; one load without it).
            crate::descriptor::reports::faulted(at, r.ExceptionAddress as usize);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            fault(1);
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            fault(2);
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // mac: the switches are read here, not in the handler.
    crate::exception_sites::on();
    if stripes() {
        striped::read_switches();
    }
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        // mac: read before any fault: the handler must not allocate.
        crate::nmt_pages::mode();
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// mac (`VICTORY_METAL_EXCEPTIONS`; one load without it): a write fault at
/// `at` that opened its block, counted by the trackers on the 4 KiB page
/// written. No allocation (the write-fault handler calls it).
fn fault_sites(g: &Guards, at: usize) {
    if !crate::exception_sites::on() {
        return;
    }
    // The trackers whose bytes lie on the 4 KiB page written, by the
    // shortest of them.
    let (block, bit) = (at / PAGE, 1u16 << ((at % PAGE) / SUB));
    let (mut shortest, mut trackers, mut ruled) = (usize::MAX, 0, true);
    for q in std::iter::once(block).chain(g.alias_of.get(&block).into_iter().flatten().copied()) {
        for c in g.holders.get(&q).into_iter().flatten() {
            ruled &= c.5 == crate::nmt_pages::Kind::Texture && !c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q);
            if sub_mask(q, c.6.0, c.6.1) & bit != 0 {
                trackers += 1;
                shortest = shortest.min(c.6.1 - c.6.0);
            }
        }
    }
    if trackers != 0 {
        crate::exception_sites::covered(if ruled { shortest } else { 0 }, trackers);
    }
    // A block nothing holds at this address, by what holds the other
    // addresses that show it.
    if !g.holders.contains_key(&block) {
        let others = g.alias_of.get(&block);
        let kinds = others
            .into_iter()
            .flatten()
            .flat_map(|p| g.holders.get(p).into_iter().flatten())
            .fold(0u8, |k, c| k | (1 << c.5 as u8));
        crate::exception_sites::elsewhere(block * PAGE, kinds, others.map_or(0, Vec::len));
    }
}

/// Whether `at` is committed memory that is read-only, as our guards make
/// it.
fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READONLY
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

/// One marked page prepared for `VICTORY_COPY_BACK_SPANS`: its base address,
/// clamped byte range `[from, to)`, and any pre-fault bytes saved while armed.
pub(crate) struct MarkedPage {
    pub(crate) page: usize,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) saved: Option<Box<[u8]>>,
}

impl Tracked {
    /// Removes saved pre-fault bytes for `pages` and omits pages the title
    /// wrote while unarmed (`MarkedKept`) under one hold of `changed` and
    /// `saved`, keeping `pages` armed until [`Tracked::unarm_marked`] right
    /// before writeback so a title fault racing the scan still saves pre-fault
    /// bytes. A page omitted so is unarmed here, as the default path
    /// (`Shadow::marked_pages`) unarms every page before it looks at it.
    pub(crate) fn prepare_marked(
        &self,
        pages: &[usize],
        start: usize,
        end: usize,
    ) -> Vec<MarkedPage> {
        if pages.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pages.len());
        #[cfg(feature = "diagnostics")]
        let mut kept = 0u64;
        {
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            for &page in pages {
                let (from, to) = (page.max(start), (page + PAGE).min(end));
                if from >= to {
                    continue;
                }
                let idx = page / PAGE;
                let before = saved.bytes.remove(&idx);
                if before.is_none() && changed.contains(&idx) {
                    if saved.armed(idx) {
                        saved.unarmed.insert(idx);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        kept += 1;
                    }
                    continue;
                }
                out.push(MarkedPage {
                    page,
                    from,
                    to,
                    saved: before,
                });
            }
        }
        #[cfg(feature = "diagnostics")]
        if kept > 0 {
            crate::copystat::add(crate::copystat::C::MarkedKept, kept);
        }
        out
    }

    /// Unarms `planned` right before writeback so our own writes do not save
    /// them again, and omits from `taken` any page that took a title fault
    /// after [`Tracked::prepare_marked`] (its bytes saved since; the scan
    /// reads them without taking them, [`Tracked::saved_now`]) so it stays
    /// changed for the next refresh.
    pub(crate) fn unarm_marked(&self, planned: &[MarkedPage], taken: &mut Vec<usize>) {
        if planned.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        let mut late_faulted = BTreeSet::new();
        for item in planned {
            let idx = item.page / PAGE;
            if saved.armed(idx) {
                saved.unarmed.insert(idx);
            }
            if saved.bytes.remove(&idx).is_some() {
                late_faulted.insert(idx);
            }
        }
        if !late_faulted.is_empty() {
            taken.retain(|p| !late_faulted.contains(p));
        }
    }
}

impl Tracked {
    /// [`Tracked::saved`] without taking them: the bytes stay for
    /// [`Tracked::unarm_marked`], which keeps such a page changed.
    pub(crate) fn saved_now(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.get(&page).cloned()
    }

    /// Whether page `page` (a page number) is armed (tests).
    #[cfg(test)]
    pub(crate) fn armed_now(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).armed(page)
    }
}

/// Batched [`Writing`] guard over sorted page-number intervals `[first, last)`.
#[must_use = "the writes must happen while this lives"]
pub(crate) struct WritingRuns {
    runs: Vec<(usize, usize)>,
}

/// Opens all guarded pages in `runs` (`[first_page, last_page)`), marks them
/// changed (saving pre-write bytes on any armed alias pages, including inside
/// the same copy), and keeps them busy under a single hold of the guard lock.
pub(crate) fn writing_runs(runs: &[(usize, usize)]) -> WritingRuns {
    if stripes() {
        return striped::writing_runs_striped(runs);
    }
    if runs.is_empty() {
        return WritingRuns { runs: Vec::new() };
    }
    let mut g = guards();
    for &(first, last) in runs {
        g.busy.push((first, last));
        changed(&mut g, first, last, true);
    }
    WritingRuns {
        runs: runs.to_vec(),
    }
}

impl WritingRuns {
    /// Ends the busy intervals and re-guards `taken` (page numbers) in one
    /// hold of the guard lock, using [`protect`] so default region and view
    /// boundary checks stay active when `VICTORY_VETTED_PAGES` is off.
    pub(crate) fn finish_and_take(mut self, tracked: &Tracked, taken: &[usize]) {
        if stripes() {
            return self.finish_and_take_striped(tracked, taken);
        }
        let runs = std::mem::take(&mut self.runs);
        if runs.is_empty() && taken.is_empty() {
            return;
        }
        let mut g = guards();
        for (first, last) in runs {
            if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                g.busy.swap_remove(i);
            }
            changed(&mut g, first, last, false);
        }
        if !taken.is_empty() {
            let mut changed_set = tracked.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let others = aliases(&g, taken);
            let unguarded = guard_aliases(&mut g, &others, &[]);
            let pages: Vec<usize> = taken
                .iter()
                .copied()
                .filter(|p| !unguarded.contains(p))
                .collect();
            for page in protect(&mut g, &pages) {
                changed_set.remove(&page);
                tracked.changed.taken(page);
            }
            set_dirty(tracked.changed.2, !changed_set.is_empty());
        }
    }
}

impl Drop for WritingRuns {
    fn drop(&mut self) {
        if stripes() {
            return self.drop_striped();
        }
        if self.runs.is_empty() {
            return;
        }
        let mut g = guards();
        for (first, last) in self.runs.drain(..) {
            if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                g.busy.swap_remove(i);
            }
            changed(&mut g, first, last, false);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_fault_under_the_guard_lock_does_not_hang() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        install();
        // SAFETY: a fresh block of our own.
        let block = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!block.is_null());
        let mut old = 0;
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualProtect(block.cast(), PAGE, PAGE_READONLY, &mut old) }, 0);
        {
            let _g = guards();
            // SAFETY: inside the block; the handler gives write access back.
            unsafe { block.add(100).write_volatile(7) };
        }
        // SAFETY: as above.
        assert_eq!(unsafe { block.add(100).read_volatile() }, 7);
        assert!(writable(block as usize));
        drop(guards());
        assert!(OPENED_UNDER_LOCK.iter().all(|s| s.load(std::sync::atomic::Ordering::Relaxed) != block as usize / PAGE));
        // SAFETY: allocated above.
        assert_ne!(unsafe { VirtualFree(block.cast(), 0, MEM_RELEASE) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn fault_tracking_follows_the_variable() {
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("yes"), false));
        // Tests keep tracking on, under Rosetta too.
        assert!(fault_tracking() || std::env::var("VICTORY_FAULT_TRACKING").as_deref() == Ok("0"));
    }

    #[test]
    fn tracking_is_opt_in_under_rosetta() {
        // The variable decides when it is set; otherwise tracking is on
        // except under Rosetta (`fault_tracking`'s default is `!rosetta()`).
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("2"), false));
        // Stores are patched exactly when tracking runs under Rosetta.
        assert_eq!(stores_need_patching(), fault_tracking() && rosetta());
    }

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    /// Frees a test's allocation at `p`, unless the guards still guard or
    /// hold a page of it: then it stays allocated, as the other tests'
    /// pools do.
    ///
    /// A copy that a batch, a page table or a widened view still holds
    /// keeps its tracker after the test drops its own handle. Freed under
    /// it, the pages stayed in `protected`, and a test running at the same
    /// time that was given the same address got them unguarded:
    /// [`protect`] skips a page it has guarded already, so the new
    /// allocation stayed writable and its writes went unseen (a guard
    /// test failed in 7 of 150 full runs on an M5 Pro, whichever drew the
    /// address; 2 of 300 with this). The title's own memory does not go
    /// this way: the runtime tells the guards when it unmaps it
    /// ([`title_memory_remapped`]).
    pub(crate) fn free(p: usize) {
        if still_watched(p) {
            return;
        }
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Whether the guards guard or hold a page of the allocation at `p`.
    pub(crate) fn still_watched(p: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // The allocation's length: its regions, while they start from `p`
        // (guarded and open pages are regions of their own).
        let mut len = 0;
        loop {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((p + len) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 || info.AllocationBase as usize != p || info.RegionSize == 0 {
                break;
            }
            len += info.RegionSize;
        }
        let (first, last) = (p / PAGE, (p + len).div_ceil(PAGE));
        let g = guards();
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    /// A tracked range that starts in reserved memory and runs into plain
    /// committed memory (the host's, as the process heap was once) never
    /// makes that memory read-only; it is left out of the tracker instead
    /// (copied whole at each use, so the tracker is never clean).
    #[test]
    fn plain_committed_memory_is_never_guarded() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // The last two blocks committed as plain private memory.
        // SAFETY: inside our reservation.
        assert!(!unsafe { VirtualAlloc((base + 2 * PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        let _ = t.take(base, base + 4 * PAGE);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(info.Protect, PAGE_READWRITE, "still writable");
        assert!(!t.changed(base / PAGE + 2) && !t.changed(base / PAGE + 3), "not tracked");
        assert_eq!(t.untracked(base, base + 4 * PAGE), [(base + 2 * PAGE, base + 4 * PAGE)], "copied whole");
        assert!(!t.clean(), "never clean");
        // SAFETY: writable, so no fault.
        unsafe { ((base + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    thread_local! {
        /// `VICTORY_HOT_OPEN` for this test thread's takes (0: as the variable).
        pub(super) static HOT_OPEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// `VICTORY_WATCH_SUBPAGES` for this test thread's faults (`None`: as the variable).
        pub(super) static SUBPAGES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        /// This test thread's write faults that opened a guarded block (the
        /// process's count has every other test's too).
        pub(super) static OPENING_FAULTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// `VICTORY_WATCH_READ_AHEAD` for this test thread's faults (`None`: as the variable).
        pub(super) static READ_AHEAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// Held by the tests that link a page to more than `MANY_VIEWS`
    /// addresses: one of them reads the count of such pages.
    fn many_links() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn hot_open_takes_a_streak_from_2_to_64() {
        assert_eq!(hot_open_rule(Some("4")), Some(4));
        assert_eq!(hot_open_rule(Some(" 64 ")), Some(64));
        for off in [None, Some(""), Some("0"), Some("1"), Some("65"), Some("yes")] {
            assert_eq!(hot_open_rule(off), None, "{off:?}");
        }
    }

    #[test]
    fn take_many_frame_windowed_hot_open_and_drop_many_opens_runs() {
        // Ours: no test that waits for frames runs meanwhile (the streaks count by frames).
        let _frames = crate::frame::timing_tests();
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(3);
        let a = track(p, 2 * PAGE, true).expect("a tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("b tracked");
        let reqs = [(&a, p, p + 2 * PAGE), (&b, p + PAGE, p + 3 * PAGE)];
        let r1 = Tracked::take_many(&reqs);
        assert_eq!(r1[0].0, [(p, p + 2 * PAGE)]);
        assert_eq!(r1[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE) && read_only(p + 2 * PAGE));
        // Repeated writes in the SAME frame do not promote (avoids opening cold
        // streaming pool pages written multiple times during a single frame).
        // SAFETY: committed pool pages.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        let r2 = Tracked::take_many(&reqs);
        assert_eq!(r2[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(r2[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(read_only(p + PAGE), "same-frame burst stays guarded");
        // Verify streak_recent_at directly on a separate page: clean-frame gap
        // resets to 1, while consecutive distinct frames promote at k=2.
        let pg_test = (p + 2 * PAGE) / PAGE;
        // Ours: frames past the live counter's, which the first take read
        // and other tests' frame waits advance (10 to 14 failed
        // when the whole library's tests ran together).
        let f = crate::frame::current() + 100;
        assert!(b.streak_recent_at(&[pg_test], 2, f).is_empty(), "first frame = 1");
        assert!(b.streak_recent_at(&[pg_test], 2, f).is_empty(), "same frame stays 1");
        assert!(b.streak_recent_at(&[pg_test], 2, f + 3).is_empty(), "gap > 1 resets to 1");
        assert_eq!(b.streak_recent_at(&[pg_test], 2, f + 4), vec![pg_test], "consecutive frame promotes");
        // Advance the live frame counter and write again so `take_many` promotes `p + PAGE`.
        crate::frame::advance_for_test();
        // SAFETY: committed pool pages.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(2) };
        let _ = Tracked::take_many(&reqs);
        assert!(writable(p + PAGE), "consecutive-frame dynamic page opened by take_many");
        assert!(read_only(p) && read_only(p + 2 * PAGE), "cold neighbors stay guarded");
        for _ in 0..RECHECK {
            let r = Tracked::take_many(&reqs);
            assert_eq!(r[0].0, [(p + PAGE, p + 2 * PAGE)]);
            assert_eq!(r[1].0, [(p + PAGE, p + 2 * PAGE)]);
        }
        assert!(read_only(p + PAGE), "re-guarded after RECHECK takes");
        assert!(a.clean() && b.clean());
        Tracked::drop_many(vec![a, b]);
        assert!(writable(p) && writable(p + PAGE) && writable(p + 2 * PAGE), "drop_many opened all pages");
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_page_written_at_every_take_is_left_open_and_still_copied() {
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(2);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p, PAGE, true).expect("tracked");
        let first = p / PAGE;
        // Changed at first: a streak of one, guarded.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE));
        // SAFETY: committed pages of ours; the handler opens the block.
        unsafe { (p as *mut u8).write_volatile(1) };
        // Changed at a second take in a row: left open, and changed in
        // every tracker holding it.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(writable(p), "left open");
        assert!(read_only(p + PAGE), "the page not written stays guarded");
        assert!(a.changed(first) && b.changed(first));
        // A write now faults nowhere, and every take still copies the page.
        // SAFETY: as above.
        unsafe { (p as *mut u8).write_volatile(2) };
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert_eq!(b.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(!a.clean() && !b.clean());
        // Shaders may write it: guarded again at its next take.
        a.arm(p, p + PAGE);
        a.disarm();
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "guarded again");
        assert!(a.clean());
        drop((a, b));
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: allocated above, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The 4 KiB pages [`open_sub`] left open in the block at `at`.
    fn open_subs(at: usize) -> u16 {
        guards().exempt.get(&(at / PAGE)).copied().unwrap_or(0)
    }

    #[test]
    fn sub_masks_cover_the_4_kib_pages_bytes_lie_on() {
        let b = 7;
        assert_eq!(sub_mask(b, b * PAGE, (b + 1) * PAGE), u16::MAX);
        assert_eq!(sub_mask(b, b * PAGE + 0x8000, b * PAGE + 0x9000), 1 << 8);
        assert_eq!(sub_mask(b, b * PAGE + 0x8fff, b * PAGE + 0x9001), 0b11 << 8, "a byte on each side");
        assert_eq!(sub_mask(b, (b - 1) * PAGE, b * PAGE + 1), 1, "clipped to the block");
        assert_eq!(sub_mask(b, b * PAGE + 0xf000, (b + 2) * PAGE), 1 << 15);
        assert_eq!(sub_mask(b, (b + 1) * PAGE, (b + 2) * PAGE), 0, "another block's");
        assert_eq!(sub_mask(b, b * PAGE + 5, b * PAGE + 5), 0, "empty");
    }

    /// `VICTORY_WATCH_SUBPAGES`: a write beside a tracker's bytes opens its
    /// 4 KiB page alone and marks nothing; a write to the bytes opens the
    /// block as before, and the next take guards all of it again.
    #[test]
    fn a_write_beside_a_trackers_bytes_opens_its_4_kib_page_alone() {
        SUBPAGES.with(|s| s.set(Some(true)));
        let p = pool(2);
        let first = p / PAGE;
        let t = track(p + 0x8000, 0x1000, true).expect("pool memory is tracked");
        assert_eq!(t.take(p + 0x8000, p + 0x9000), [(p + 0x8000, p + 0x9000)]);
        assert!(read_only(p) && !t.changed(first));
        // SAFETY: committed pages of ours; the handler gives write access back.
        unsafe { ((p + 0x1000) as *mut u8).write_volatile(1) };
        assert!(writable(p + 0x1000), "the page written is open");
        assert!(read_only(p) && read_only(p + 0x2000) && read_only(p + 0x8000), "the block's other pages stay guarded");
        assert!(!t.changed(first), "nothing is marked");
        assert_eq!(open_subs(p), 1 << 1);
        // The host guards 4 KiB at a time too: the page after it still stops a write.
        // SAFETY: as above.
        unsafe { ((p + 0x2000) as *mut u8).write_volatile(2) };
        assert_eq!(open_subs(p), 0b11 << 1, "a second fault, for the second page");
        // SAFETY: as above; open pages take writes with no fault.
        unsafe { ((p + 0x1004) as *mut u8).write_volatile(3) };
        assert!(!t.changed(first) && read_only(p + 0x8000));
        // The tracker's own bytes: the block opens whole, as before.
        // SAFETY: as above.
        unsafe { ((p + 0x8010) as *mut u8).write_volatile(4) };
        assert!(t.changed(first) && writable(p) && writable(p + 0x8000));
        assert_eq!(open_subs(p), 0, "an open block has no such pages");
        assert_eq!(t.take(p + 0x8000, p + 0x9000), [(p + 0x8000, p + 0x9000)]);
        assert!(read_only(p + 0x1000) && read_only(p + 0x2000), "guarded whole again at the take");
        drop(t);
        SUBPAGES.with(|s| s.set(None));
        free(p);
    }

    /// A tracker made on a page left open guards it again; so does a new
    /// address for the block.
    #[test]
    fn a_new_tracker_or_address_guards_an_open_page_again() {
        SUBPAGES.with(|s| s.set(Some(true)));
        let p = pool(1);
        let first = p / PAGE;
        let t = track(p + 0x8000, 0x1000, true).expect("tracked");
        t.take(p + 0x8000, p + 0x9000);
        // SAFETY: committed pages of ours; the handler gives write access back.
        unsafe {
            ((p + 0x1000) as *mut u8).write_volatile(1);
            ((p + 0x3000) as *mut u8).write_volatile(1);
        }
        assert_eq!(open_subs(p), 0b101 << 1);
        // A tracker whose bytes lie on one of them: that page is guarded again.
        let u = track(p + 0x1800, 0x100, true).expect("tracked");
        assert!(read_only(p + 0x1000), "guarded again for the new tracker");
        assert!(writable(p + 0x3000), "the other stays open");
        assert_eq!(open_subs(p), 1 << 3);
        // A write to it is the new tracker's: the block opens and both are marked, as before.
        // SAFETY: as above.
        unsafe { ((p + 0x1800) as *mut u8).write_volatile(2) };
        assert!(u.changed(first) && t.changed(first) && writable(p + 0x8000));
        // Guarded again, a page opened again, and then another address shows the block.
        t.take(p + 0x8000, p + 0x9000);
        u.take(p + 0x1800, p + 0x1900);
        // SAFETY: as above.
        unsafe { ((p + 0x3000) as *mut u8).write_volatile(3) };
        assert_eq!(open_subs(p), 1 << 3);
        title_memory_aliased(p, &[0x7e10_0000_0000]);
        assert!(read_only(p + 0x3000), "guarded again for the new address");
        assert_eq!(open_subs(p), 0);
        title_memory_remapped(p, PAGE);
        drop((t, u));
        SUBPAGES.with(|s| s.set(None));
        free(p);
    }

    /// The rule holds through the addresses that show a block: a write at
    /// an address nothing holds, beside the bytes tracked at another, opens
    /// its page alone; on the bytes, it marks the tracker there.
    #[test]
    fn a_write_at_another_address_beside_the_bytes_tracked_opens_its_page_alone() {
        SUBPAGES.with(|s| s.set(Some(true)));
        let (a, c) = (pool(1), pool(1));
        let t = track(a + 0x8000, 0x1000, true).expect("tracked");
        title_memory_aliased(c, &[a]);
        t.take(a + 0x8000, a + 0x9000);
        assert!(read_only(a) && read_only(c), "guarded at both addresses");
        // SAFETY: committed pages of ours; the handler gives write access back.
        unsafe { ((c + 0x1000) as *mut u8).write_volatile(1) };
        assert!(writable(c + 0x1000) && read_only(c + 0x8000) && read_only(a + 0x1000));
        assert!(!t.changed(a / PAGE), "nothing is marked");
        assert_eq!((open_subs(c), open_subs(a)), (1 << 1, 0));
        // SAFETY: as above.
        unsafe { ((c + 0x8000) as *mut u8).write_volatile(2) };
        assert!(t.changed(a / PAGE), "a write on the tracked bytes, through the other address, is seen");
        title_memory_remapped(c, PAGE);
        drop(t);
        SUBPAGES.with(|s| s.set(None));
        free(a);
        free(c);
    }

    /// Where the rule does not hold the block opens whole, as without the
    /// switch: a host copy's tracker, an armed page, and the switch off.
    #[test]
    fn other_trackers_and_armed_pages_open_whole_blocks() {
        let beside = |p: usize| {
            // SAFETY: committed pages of ours; the handler gives write access back.
            unsafe { ((p + 0x1000) as *mut u8).write_volatile(1) };
        };
        // Off: as before.
        SUBPAGES.with(|s| s.set(Some(false)));
        let p = pool(1);
        let t = track(p + 0x8000, 0x1000, true).expect("tracked");
        t.take(p + 0x8000, p + 0x9000);
        beside(p);
        assert!(t.changed(p / PAGE) && writable(p + 0x8000), "off: the block opens and is marked");
        drop(t);
        free(p);
        SUBPAGES.with(|s| s.set(Some(true)));
        // A host copy's tracker.
        let p = pool(1);
        let t = track_copy(p + 0x8000, 0x1000, true).expect("tracked");
        t.take(p + 0x8000, p + 0x9000);
        beside(p);
        assert!(t.changed(p / PAGE) && writable(p + 0x8000), "a host copy: the block opens and is marked");
        assert_eq!(open_subs(p), 0);
        drop(t);
        free(p);
        // An armed page.
        let p = pool(1);
        let t = track(p + 0x8000, 0x1000, true).expect("tracked");
        t.take(p + 0x8000, p + 0x9000);
        t.arm(p, p + PAGE);
        beside(p);
        assert!(t.changed(p / PAGE) && writable(p + 0x8000), "armed: the block opens and is marked");
        t.disarm();
        drop(t);
        free(p);
        SUBPAGES.with(|s| s.set(None));
    }

    /// `VICTORY_NMT_PAGES=views`: a page shown at more
    /// than 64 addresses is left unguarded and copied at every take; armed,
    /// it is guarded at its take as before.
    #[test]
    fn a_page_shown_at_many_addresses_is_left_open_with_views() {
        let _many = many_links();
        crate::nmt_pages::tests::set(Some("views"));
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        // Links to 65 addresses with nothing mapped (only the links count).
        let far: Vec<usize> = (0..65).map(|k| 0x7e00_0000_0000 + k * PAGE).collect();
        title_memory_aliased(p, &far);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(writable(p), "shown at many addresses: left open");
        assert!(read_only(p + PAGE), "the other page is guarded");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)], "copied at every take");
        // Shaders may write it: guarded at its take.
        t.arm(p, p + PAGE);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "armed: guarded");
        assert!(!t.changed(p / PAGE));
        t.disarm();
        title_memory_remapped(p, PAGE);
        drop(t);
        crate::nmt_pages::tests::set(None);
        free(p);
    }

    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// mac (`VICTORY_PREP_FLUSH`): takes made together take what each take
    /// would on its own: the same runs, the pages guarded (a write faults and
    /// marks every tracker again), a page two trackers hold guarded once.
    #[test]
    fn takes_made_together_take_what_each_would() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        let runs = Tracked::take_many(&[(&a, p, p + 4 * PAGE), (&b, p, p + 4 * PAGE), (&a, p, p + PAGE)]);
        assert_eq!(runs[0], (vec![(p, p + 4 * PAGE)], Vec::new()));
        assert_eq!(runs[1], (vec![(p + PAGE, p + 3 * PAGE)], Vec::new()));
        // Taken by the first request already.
        assert_eq!(runs[2], (vec![(p, p + PAGE)], Vec::new()), "pages asked once each, as seen before the hold");
        assert!(a.clean() && b.clean());
        assert!(read_only(p) && read_only(p + 3 * PAGE));
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block and marks both trackers.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        // Part of a page: copied, and it stays changed.
        let runs = Tracked::take_many(&[(&a, p + PAGE + 16, p + PAGE + 32)]);
        assert_eq!(runs[0].0, [(p + PAGE + 16, p + PAGE + 32)]);
        assert!(a.changed(p / PAGE + 1));
        let runs = Tracked::take_many(&[(&b, p, p + 4 * PAGE), (&a, p, p + 4 * PAGE)]);
        assert_eq!(runs[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean() && b.clean() && read_only(p + PAGE));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        // This test tracks a mostly free address range. In the parallel suite,
        // other tests can map their views in its holes even after both of our
        // allocations succeed. Keep those views out of this address space.
        const CHILD: &str = "VICTORY_TEST_FOREIGN_WINDOW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_range_over_foreign_memory_guards_only_the_runtimes";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run foreign-window test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "foreign-window child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe { ((p + page * PAGE + 8) as *mut u8).write_volatile(value) };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!([saved(0), saved(1), saved(2), saved(3)], [Some(1), None, Some(0), None]);
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    thread_local! {
        /// `VirtualProtect` calls this thread made in `protect`.
        pub(crate) static PROTECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `single` views of one page each side by side, as the runtime's page
    /// mappings make them, then one view of `single` pages: the address of
    /// the first, and of the long one.
    fn views_side_by_side(single: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = 2 * single * PAGE;
        // SAFETY: a pagefile section and a placeholder of our own, split
        // and filled with views of the section; the test keeps them.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, offset: usize, n: usize| {
                VirtualFree(at as *mut _, n * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    offset as u64,
                    n * PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, at);
            };
            for k in 0..single {
                map(base + k * PAGE, k * PAGE, 1);
            }
            let long = base + single * PAGE;
            map(long, single * PAGE, single);
            (base, long)
        }
    }

    /// Guarding pages of separate views takes one call per view, not a
    /// call over all of them that fails first and then one per page.
    #[test]
    fn takes_guard_one_view_per_call() {
        let calls = || PROTECTS.with(std::cell::Cell::get);
        // With the stripes (`VICTORY_WATCH_STRIPES`) a view that lies on two
        // of them is guarded by a call in each.
        let in_calls = |at: usize| {
            let stripes_of: BTreeSet<usize> = (0..4).map(|k| striped::page_stripe(at / PAGE + k)).collect();
            if stripes() { stripes_of.len() } else { 1 }
        };
        // Four one-page views and a four-page view, taken together.
        let (base, long) = views_side_by_side(4);
        let t = track(base, 8 * PAGE, true).expect("views are tracked");
        let before = calls();
        assert_eq!(t.take(base, base + 8 * PAGE), [(base, base + 8 * PAGE)]);
        assert_eq!(calls() - before, 4 + in_calls(long));
        assert!((0..8).all(|k| read_only(base + k * PAGE)));
        drop(t);
        // Each kind alone, written after: the guards catch it.
        let (base, long) = views_side_by_side(4);
        for (at, want) in [(base, 4), (long, in_calls(long))] {
            let t = track(at, 4 * PAGE, true).expect("views are tracked");
            let before = calls();
            assert_eq!(t.take(at, at + 4 * PAGE), [(at, at + 4 * PAGE)]);
            assert_eq!(calls() - before, want, "calls for the views at {at:#x}");
            for k in 0..4 {
                assert!(read_only(at + k * PAGE), "page {k} at {at:#x} guarded");
            }
            // Guarded, they mark the tracker when written.
            // SAFETY: a page of the views; the handler opens it.
            unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
            assert!(t.changed(at / PAGE + 2));
            assert!(!t.changed(at / PAGE + 1));
        }
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert!(read_only(a + PAGE), "marked, still guarded: no call to guard it again");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// Pages are reported aliased while the runtime says they are shown
    /// twice, and not after either mapping changes.
    #[test]
    fn aliased_pages_are_found_by_range() {
        let (a, b) = twin_views(3);
        assert!(
            aliased(a, 1) && aliased(b + 2 * PAGE + 5, 10),
            "either view, any byte"
        );
        assert!(aliased(a + PAGE - 1, 2), "a range that reaches a page");
        assert!(!aliased(a, 0), "no bytes");
        let plain = pool(1);
        assert!(!aliased(plain, PAGE));
        free(plain);
        // One page shown once only again: its link goes, the others stay.
        title_memory_remapped(b + PAGE, PAGE);
        assert!(!aliased(a + PAGE, PAGE) && !aliased(b + PAGE, PAGE));
        assert!(aliased(a, PAGE) && aliased(b + 2 * PAGE, PAGE));
        assert!(aliased(a, usize::MAX), "no overflow");
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// `VICTORY_NMT_COPIES=locks`: a take of pages that
    /// are still guarded, with every other mapping of them (a retake marked
    /// them), is made with the lock shared and no protection call; a title
    /// write after it still faults and is seen through both mappings, and
    /// the take after that guards the page that write opened.
    #[test]
    fn a_take_of_guarded_pages_needs_no_protection_call() {
        crate::nmt_copies::tests::set(Some("locks"));
        let calls = || PROTECTS.with(std::cell::Cell::get);
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        retake(a + PAGE + 16, 32);
        assert!(!t.clean() && !u.clean());
        let before = calls();
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), before, "taken with the lock shared");
        assert!(t.clean() && u.clean());
        // SAFETY: the second view, guarded all along: the handler opens it.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE), "the write is seen");
        // The other mapping is open now: guarded again under the lock for writing.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert!(calls() > before);
        let after = calls();
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), after, "both mappings guarded: shared again");
        assert!(t.clean() && u.clean());
        drop((t, u));
        crate::nmt_copies::tests::set(None);
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    // The tests of the stripes (they hold without `VICTORY_WATCH_STRIPES` too).

    #[test]
    fn heap_and_heavily_shared_pages_never_hot_open() {
        // Ours: no other test advances the frame meanwhile (the streaks count by frames).
        let _frames = crate::frame::timing_tests();
        HOT_OPEN.with(|k| k.set(2));
        // Descriptor heap pages must stay guarded across repeated takes so
        // `sync_heaps` does not re-scan open pages on every submission.
        let ph = pool(2);
        let heap = track_heap(ph, 2 * PAGE, true).expect("heap tracked");
        assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + 2 * PAGE)]);
        assert!(read_only(ph));
        for v in 1u8..=4 {
            // SAFETY: committed pool page.
            unsafe { (ph as *mut u8).write_volatile(v) };
            assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + PAGE)]);
            assert!(read_only(ph), "heap page stays guarded on take #{v}");
            assert!(heap.clean());
        }
        drop(heap);

        // Moderately shared non-heap dynamic pages (e.g. 3 holders) CAN hot-open
        // across consecutive frames to avoid per-frame fault thrashing, while
        // heavily shared pages (>64 holders) stay guarded.
        let pm = pool(1);
        let m_trackers: Vec<Tracked> = (0..3).map(|_| track(pm, PAGE, true).expect("m")).collect();
        let m_reqs: Vec<(&Tracked, usize, usize)> = m_trackers.iter().map(|t| (t, pm, pm + PAGE)).collect();
        let _ = Tracked::take_many(&m_reqs);
        assert!(read_only(pm));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: committed pool page.
            unsafe { (pm as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&m_reqs);
        }
        assert!(writable(pm), "3-holder per-frame hot texture page should hot-open");
        Tracked::drop_many(m_trackers);

        let ps = pool(1);
        let s_trackers: Vec<Tracked> = (0..65).map(|_| track(ps, PAGE, true).expect("s")).collect();
        let s_reqs: Vec<(&Tracked, usize, usize)> = s_trackers.iter().map(|t| (t, ps, ps + PAGE)).collect();
        let _ = Tracked::take_many(&s_reqs);
        assert!(read_only(ps));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: committed pool page.
            unsafe { (ps as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&s_reqs);
            assert!(read_only(ps), "65-holder shared page stays guarded on frame #{v}");
        }
        Tracked::drop_many(s_trackers);
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds them.
        unsafe {
            VirtualFree(ph as *mut _, 0, MEM_RELEASE);
            VirtualFree(pm as *mut _, 0, MEM_RELEASE);
            VirtualFree(ps as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Multiple writers faulting on the exact same page while a taker rapidly
    /// re-guards it must never observe a stale read-only protection inside
    /// `on_write`'s `writable(at)` check or lose the final write.
    #[test]
    fn concurrent_faults_and_rapid_reguard_never_miss_writable() {
        use std::sync::atomic::AtomicUsize;
        let base = pool(2);
        let t = Arc::new(track_heap(base, 2 * PAGE, false).expect("pool memory is tracked"));
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
        let remaining = Arc::new(AtomicUsize::new(4));
        let mut writers = Vec::new();
        for w in 0..4usize {
            let rem_w = remaining.clone();
            writers.push(std::thread::spawn(move || {
                for iter in 0..400u32 {
                    let off = ((w * 64 + (iter as usize % 8) * 8) % PAGE) & !3;
                    // SAFETY: within our allocated pool; faults are handled by `on_write`.
                    unsafe { ((base + off) as *mut u32).write_volatile(iter.wrapping_add(1)) };
                    unsafe { ((base + PAGE + off) as *mut u32).write_volatile(iter.wrapping_add(1)) };
                    if iter % 4 == 0 {
                        std::thread::yield_now();
                    }
                }
                rem_w.fetch_sub(1, Ordering::Release);
            }));
        }
        let t_taker = t.clone();
        let rem_t = remaining.clone();
        let taker = std::thread::spawn(move || {
            let mut takes = 0usize;
            while rem_t.load(Ordering::Acquire) > 0 || takes < 40 {
                let _ = t_taker.take(base, base + 2 * PAGE);
                takes += 1;
            }
        });
        for h in writers {
            h.join().expect("writer thread completed without unhandled fault");
        }
        taker.join().expect("taker thread completed");
        // Final write after contention must still be seen cleanly.
        let _ = t.take(base, base + 2 * PAGE);
        // SAFETY: guarded pool page.
        unsafe { (base as *mut u32).write_volatile(0xCAFE_BABE) };
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
    }

    #[test]
    fn striped_fault_and_take_many_never_lose_writes() {
        // Allocate pages spanning multiple 4 MiB stripes and hammer concurrent
        // write faults + `take_many` across threads to verify out-of-lock
        // `VirtualProtect` loses zero writes and never deadlocks.
        let bases: Vec<usize> = (0..4).map(|_| pool(2)).collect();
        let trackers: Vec<Arc<Tracked>> = bases
            .iter()
            .map(|&b| Arc::new(track(b, 2 * PAGE, true).expect("tracked")))
            .collect();
        {
            let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
            let _ = Tracked::take_many(&reqs);
        }
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for (idx, &base) in bases.iter().enumerate() {
            let done_w = done.clone();
            threads.push(std::thread::spawn(move || {
                for step in 1u8..=40 {
                    // SAFETY: committed pool pages owned by this test.
                    unsafe {
                        (base as *mut u8).write_volatile(step.wrapping_add(idx as u8));
                        ((base + PAGE) as *mut u8).write_volatile(step);
                    }
                    std::thread::yield_now();
                }
                done_w.store(true, Ordering::Release);
            }));
        }
        for _ in 0..80 {
            let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
            let _ = Tracked::take_many(&reqs);
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        for th in threads {
            th.join().expect("writer thread");
        }
        // One final write to every page after writers stop must be observed by `take_many`.
        for (idx, &base) in bases.iter().enumerate() {
            // SAFETY: committed pool pages owned by this test.
            unsafe { (base as *mut u8).write_volatile(0xA0 + idx as u8) };
        }
        let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
        let runs = Tracked::take_many(&reqs);
        for (idx, (copy, zero)) in runs.iter().enumerate() {
            assert!(zero.is_empty());
            assert!(
                copy.iter().any(|&(a, b)| a <= bases[idx] && bases[idx] < b),
                "final write to tracker {idx} must not be lost"
            );
        }
        let owned: Vec<Tracked> = trackers
            .into_iter()
            .map(|t| Arc::try_unwrap(t).unwrap_or_else(|_| panic!("sole owner")))
            .collect();
        Tracked::drop_many(owned);
        for base in bases {
            // SAFETY: ours, no tracker holds them.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn track_many_global_take_many_and_written_pages_coalesce() {
        let p = pool(4);
        let made = track_many(&[
            (p + 3 * PAGE, PAGE, true),
            (p + PAGE, PAGE, true),
            (p, PAGE, true),
            (p + 2 * PAGE, PAGE, true),
        ]);
        let trackers: Vec<Tracked> = made.into_iter().map(|t| t.expect("pool tracked")).collect();
        let mut expected_stripes: Vec<usize> = (0..4).map(|k| striped::page_stripe((p + k * PAGE) / PAGE)).collect();
        expected_stripes.sort_unstable();
        expected_stripes.dedup();
        // Ours: without the stripes the four are one run, guarded in one call.
        if !stripes() {
            expected_stripes.truncate(1);
        }
        // Unsorted request order still coalesces all contiguous pages per 4 MiB stripe.
        let before = PROTECTS.with(std::cell::Cell::get);
        let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (t, t.start, t.end)).collect();
        let runs = Tracked::take_many(&reqs);
        let calls = PROTECTS.with(std::cell::Cell::get) - before;
        assert_eq!(
            calls,
            expected_stripes.len(),
            "global sort/dedup should guard contiguous pages in 1 VirtualProtect per stripe"
        );
        assert!(runs.iter().all(|(c, z)| c.len() == 1 && z.is_empty()));
        assert!(trackers.iter().all(Tracked::clean));
        assert!((0..4).all(|k| read_only(p + k * PAGE)));

        if !stripes() {
            // Ours: without the stripes each is a write that ends at once: opened and marked.
            title_memory_written_pages(&[p + 2 * PAGE, p, p + 3 * PAGE, p + PAGE]);
            assert!((0..4).all(|k| writable(p + k * PAGE)));
            assert!(trackers.iter().all(|t| !t.clean()));
        } else {
            // Batched external write notification marks all 4 trackers
            // dirty while keeping pages guarded (`PAGE_READONLY`) so the follow-up `take_many`
            // takes them without any `VirtualProtect` syscalls and never promotes
            // external-write-only pages to `VICTORY_HOT_OPEN`.
            let _frames = crate::frame::timing_tests();
            HOT_OPEN.with(|k| k.set(2));
            for _ in 0..3 {
                crate::frame::advance_for_test();
                title_memory_written_pages(&[p + 2 * PAGE, p, p + 3 * PAGE, p + PAGE]);
                assert!((0..4).all(|k| read_only(p + k * PAGE)), "external writes keep pages guarded");
                assert!(trackers.iter().all(|t| !t.clean()));
                let before_ext = PROTECTS.with(std::cell::Cell::get);
                let runs_ext = Tracked::take_many(&reqs);
                let calls_ext = PROTECTS.with(std::cell::Cell::get) - before_ext;
                assert!(runs_ext.iter().all(|(c, z)| c.len() == 1 && z.is_empty()));
                assert!(trackers.iter().all(Tracked::clean));
                assert!((0..4).all(|k| read_only(p + k * PAGE)), "external writes must not hot-open pages");
                if crate::nmt_copies::locks() {
                    assert_eq!(calls_ext, 0, "already-guarded external writes need 0 VirtualProtect calls");
                }
            }
            HOT_OPEN.with(|k| k.set(0));
        }

        Tracked::drop_many(trackers);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn writing_guarantees_writable_under_concurrent_faults_and_takes() {
        let p = pool(2);
        let t = Arc::new(track(p, 2 * PAGE, true).expect("tracked"));
        let _ = t.take(p, p + 2 * PAGE);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t_take = t.clone();
        let stop_take = stop.clone();
        let th_take = std::thread::spawn(move || {
            while !stop_take.load(Ordering::Acquire) {
                let _ = Tracked::take_many(&[(&*t_take, p, p + 2 * PAGE)]);
            }
        });
        let stop_fault = stop.clone();
        let th_fault = std::thread::spawn(move || {
            let mut v = 1u8;
            while !stop_fault.load(Ordering::Acquire) {
                // SAFETY: committed pool page owned by this test.
                unsafe { (p as *mut u8).write_volatile(v) };
                v = v.wrapping_add(1);
            }
        });
        for _ in 0..80 {
            let _w = writing(p, 2 * PAGE);
            assert!(writable(p) && writable(p + PAGE), "writing() must guarantee PAGE_READWRITE");
        }
        stop.store(true, Ordering::Release);
        th_take.join().expect("take thread");
        th_fault.join().expect("fault thread");
        drop(t);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_NMT_PAGES=views` holds in the batched take as in a single one.
    #[test]
    fn take_many_leaves_pages_shown_at_many_addresses_open_with_views() {
        let _many = many_links();
        crate::nmt_pages::tests::set(Some("views"));
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        // Links to 65 addresses with nothing mapped (only the links count).
        let far: Vec<usize> = (0..65).map(|k| 0x7d00_0000_0000 + k * PAGE).collect();
        title_memory_aliased(p, &far);
        let reqs = [(&t, p, p + 2 * PAGE)];
        assert_eq!(Tracked::take_many(&reqs)[0].0, [(p, p + 2 * PAGE)]);
        assert!(writable(p), "shown at many addresses: left open");
        assert!(read_only(p + PAGE), "the other page is guarded");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(Tracked::take_many(&reqs)[0].0, [(p, p + PAGE)], "copied at every take");
        title_memory_remapped(p, PAGE);
        drop(t);
        crate::nmt_pages::tests::set(None);
        free(p);
    }

    #[test]
    fn aliased_write_faults_promote_to_hot_open_and_sequential_heap_faults_read_ahead() {
        // 1. Aliased CPU write faults on staging VA `b` (aliased to tracked texture VA `a`)
        //    must record `a` as faulted so `a` and `b` promote to `VICTORY_HOT_OPEN` across
        //    consecutive frames instead of faulting forever.
        // Both parts are the stripes' paths' (`VICTORY_WATCH_STRIPES`): only there
        // does a streak count the frames a block faulted in, and only there is the read-ahead.
        if !stripes() {
            return;
        }
        // Ours: no other test advances the frame meanwhile.
        let _frames = crate::frame::timing_tests();
        HOT_OPEN.with(|k| k.set(2));
        let a = pool(1);
        let b = pool(1);
        let tex = track(a, PAGE, true).expect("tex tracked");
        title_memory_aliased(b, &[a]);
        let reqs = [(&tex, a, a + PAGE)];
        let _ = Tracked::take_many(&reqs);
        assert!(read_only(a) && read_only(b), "both primary and alias guarded");

        crate::frame::advance_for_test();
        // SAFETY: committed pool page; triggers aliased write fault on `b`.
        unsafe { (b as *mut u8).write_volatile(1) };
        let _ = Tracked::take_many(&reqs);
        assert!(read_only(a) && read_only(b), "1 frame is below k=2");

        crate::frame::advance_for_test();
        // SAFETY: second consecutive frame faulting through alias `b`.
        unsafe { (b as *mut u8).write_volatile(2) };
        let _ = Tracked::take_many(&reqs);
        assert!(writable(a) && writable(b), "aliased dynamic pages promoted to hot-open");

        title_memory_remapped(b, PAGE);
        drop(tex);
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds them.
        unsafe {
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
            VirtualFree(b as *mut _, 0, MEM_RELEASE);
        }

        // 2. Sequential descriptor-heap writes trigger adaptive same-stripe read-ahead
        //    (1 -> 2 -> 4 -> 8 pages), opening 16 consecutive pages with far fewer than 16 faults.
        //    Ours: with its switch (`VICTORY_WATCH_READ_AHEAD`).
        READ_AHEAD.with(|r| r.set(Some(true)));
        let h = pool(16);
        let heap = track_heap(h, 16 * PAGE, true).expect("heap tracked");
        let _ = heap.take(h, h + 16 * PAGE);
        assert!((0..16).all(|k| read_only(h + k * PAGE)));
        LAST_FAULT.with(|c| c.set((0, 0)));
        // Ours: this thread's faults (the process's count failed when other tests ran beside it).
        let faults_before = OPENING_FAULTS.with(std::cell::Cell::get);
        for k in 0..16 {
            // SAFETY: committed heap pool page.
            unsafe { ((h + k * PAGE) as *mut u8).write_volatile((k + 1) as u8) };
        }
        let faults_taken = OPENING_FAULTS.with(std::cell::Cell::get) - faults_before;
        assert!(
            faults_taken <= 7,
            "sequential 16-page heap write should read-ahead (expected <= 7 faults, got {faults_taken})"
        );
        assert!((0..16).all(|k| writable(h + k * PAGE)));
        assert_eq!(heap.take(h, h + 16 * PAGE), [(h, h + 16 * PAGE)]);
        drop(heap);
        READ_AHEAD.with(|r| r.set(None));
        // Ours: and without the switch each block takes its own fault.
        let heap = track_heap(h, 16 * PAGE, true).expect("heap tracked");
        let _ = heap.take(h, h + 16 * PAGE);
        READ_AHEAD.with(|r| r.set(Some(false)));
        let faults_before = OPENING_FAULTS.with(std::cell::Cell::get);
        for k in 0..16 {
            // SAFETY: committed heap pool page.
            unsafe { ((h + k * PAGE) as *mut u8).write_volatile((k + 1) as u8) };
        }
        assert_eq!(OPENING_FAULTS.with(std::cell::Cell::get) - faults_before, 16, "a fault a block without the read-ahead");
        READ_AHEAD.with(|r| r.set(None));
        drop(heap);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(h as *mut _, 0, MEM_RELEASE) };
    }

    /// `MANY_VIEW_PAGES` tracks pages crossing `MANY_VIEWS` on alias add/remap,
    /// and chunked `take_many` (> 256 pages) clears and re-guards every chunk
    /// boundary accurately.
    #[test]
    fn many_view_pages_counter_and_chunked_take_many_stay_exact() {
        // Ours: no other test links a page to that many addresses meanwhile.
        let _many = many_links();
        let before = MANY_VIEW_PAGES.load(Ordering::Acquire);
        let hub = 0x7000_0000usize;
        let spokes: Vec<usize> = (1..=crate::nmt_pages::MANY_VIEWS + 2).map(|i| hub + i * PAGE).collect();
        for &s in &spokes {
            title_memory_aliased(hub, &[s]);
        }
        assert_eq!(
            MANY_VIEW_PAGES.load(Ordering::Acquire),
            before + 1,
            "hub page with > MANY_VIEWS aliases increments MANY_VIEW_PAGES"
        );
        title_memory_remapped(spokes[0], PAGE);
        assert_eq!(MANY_VIEW_PAGES.load(Ordering::Acquire), before + 1);
        title_memory_remapped(spokes[1], PAGE);
        assert_eq!(
            MANY_VIEW_PAGES.load(Ordering::Acquire),
            before,
            "dropping back to MANY_VIEWS aliases decrements MANY_VIEW_PAGES"
        );
        title_memory_remapped(hub, PAGE);
        assert_eq!(MANY_VIEW_PAGES.load(Ordering::Acquire), before);

        // Multi-chunk (> 256 pages) `take_many`: first take guards all 300 pages,
        // second take via `title_memory_written_pages` exercises the read-taken
        // chunked fast clear across chunk boundaries, and a subsequent CPU write
        // across the chunk boundary is still caught.
        let n_pages = 300usize;
        let base = pool(n_pages);
        let t1 = track(base, 160 * PAGE, false).expect("tracked");
        let t2 = track(base + 140 * PAGE, 160 * PAGE, false).expect("tracked");
        let first = Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert_eq!(first[0].0, [(base, base + 160 * PAGE)]);
        assert_eq!(first[1].0, [(base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(t1.clean() && t2.clean());

        // Mark all 300 pages written without opening guards -> exercises chunked
        // `read_taken` + O(1) `clear_taken` across > 256 pages.
        let addrs: Vec<usize> = (0..n_pages).map(|i| base + i * PAGE).collect();
        title_memory_written_pages(&addrs);
        assert!(!t1.clean() && !t2.clean());
        let second =
            Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert_eq!(second[0].0, [(base, base + 160 * PAGE)]);
        assert_eq!(second[1].0, [(base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(t1.clean() && t2.clean(), "chunked read_taken must clear all trackers");

        // Write on pages straddling the 256-page chunk boundary (255 and 258,
        // non-adjacent so sequential write-fault read-ahead stays inactive).
        // SAFETY: guarded pool pages.
        unsafe {
            ((base + 255 * PAGE) as *mut u32).write_volatile(1);
            ((base + 258 * PAGE) as *mut u32).write_volatile(2);
        }
        let third = Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(third[0].0.is_empty());
        assert_eq!(third[1].0, [(base + 255 * PAGE, base + 256 * PAGE), (base + 258 * PAGE, base + 259 * PAGE)]);
    }

    /// Dropping a tracker (`drop` and `drop_many`) or remapping a held page
    /// must unguard any unheld alias pages that were guarded solely on its
    /// behalf, while keeping aliases that remain watched by another holder.
    #[test]
    fn dropping_and_remapping_held_pages_unguards_orphan_aliases() {
        // Ours: the stripes' paths alone do this; without them such a guard stays, as before.
        if !stripes() {
            return;
        }
        let base = pool(6);
        let held_a = base;
        let alias_a = base + PAGE;
        let held_b = base + 2 * PAGE;
        let alias_b = base + 3 * PAGE;
        let held_c = base + 4 * PAGE;
        let alias_c = base + 5 * PAGE;

        // 1. Tracked::drop unguards alias_a when held_a drops.
        title_memory_aliased(alias_a, &[held_a]);
        let ta = track(held_a, PAGE, false).expect("tracked");
        assert_eq!(ta.take(held_a, held_a + PAGE), [(held_a, held_a + PAGE)]);
        assert!(read_only(held_a) && read_only(alias_a));
        drop(ta);
        assert!(!read_only(held_a) && !read_only(alias_a), "drop must unguard orphan alias");
        assert!(!guards().protected.contains(&(alias_a / PAGE)));
        title_memory_remapped(held_a, 2 * PAGE);

        // 2. Tracked::drop_many unguards alias_b when held_b drops, but keeps
        //    alias_b guarded if another held page still aliases it.
        title_memory_aliased(alias_b, &[held_b, held_c]);
        let tb = track(held_b, PAGE, false).expect("tracked");
        let tc = track(held_c, PAGE, false).expect("tracked");
        assert_eq!(tb.take(held_b, held_b + PAGE), [(held_b, held_b + PAGE)]);
        assert_eq!(tc.take(held_c, held_c + PAGE), [(held_c, held_c + PAGE)]);
        assert!(read_only(alias_b));
        Tracked::drop_many(vec![tb]);
        assert!(read_only(alias_b), "alias_b still watched via held_c");
        Tracked::drop_many(vec![tc]);
        assert!(!read_only(alias_b), "drop_many must unguard alias_b once all holders drop");
        assert!(!guards().protected.contains(&(alias_b / PAGE)));
        title_memory_remapped(held_b, 3 * PAGE);

        // 3. title_memory_remapped on held_c unguards alias_c (outside remap range).
        title_memory_aliased(alias_c, &[held_c]);
        let tc2 = track(held_c, PAGE, false).expect("tracked");
        assert_eq!(tc2.take(held_c, held_c + PAGE), [(held_c, held_c + PAGE)]);
        assert!(read_only(held_c) && read_only(alias_c));
        title_memory_remapped(held_c, PAGE);
        assert!(!read_only(held_c));
        assert!(!read_only(alias_c), "remap must unguard former alias outside remap range");
        assert!(!guards().protected.contains(&(alias_c / PAGE)));
        drop(tc2);
        title_memory_remapped(alias_c, PAGE);
    }
}
