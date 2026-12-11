//! mac (`VICTORY_HEAP_PROFILE=1`, a diagnostic, off unless set): who holds the heap of our own
//! code. The binary's global allocator ([`HeapProfile`]) passes every call to the system
//! allocator; with the switch on it also counts the bytes and blocks alive (by power-of-two
//! size class too) and samples the call stacks of allocations, one every [`interval`] bytes
//! allocated, so that the bytes each call site still holds can be told. A line every ten
//! seconds names the sites that hold the most and those that grew the most since the last
//! line, as `victory.exe+0x...` addresses (`tools/macos/symbolize-profile.sh` names them).
//! `VICTORY_HEAP_PROFILE=<KiB>` sets the sampling interval (64 KiB with `1`).
//!
//! Nothing here allocates on the allocator's own paths: the tables are static, and a sampled
//! block is found again at its free by its address. Off, a call costs one relaxed load.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The binary's global allocator: the system allocator, counted and sampled while the switch is on.
pub struct HeapProfile;

static ON: AtomicBool = AtomicBool::new(false);
/// Bytes between two samples.
static INTERVAL: AtomicU64 = AtomicU64::new(64 << 10);
/// Bytes and blocks alive (made since the switch was read), and bytes made since then.
static LIVE: [AtomicI64; 2] = [const { AtomicI64::new(0) }; 2];
static MADE: AtomicU64 = AtomicU64::new(0);
/// Bytes and blocks alive by size class (the size's `ilog2`).
static CLASSES: [[AtomicI64; 2]; 48] = [const { [const { AtomicI64::new(0) }; 2] }; 48];
/// Samples not kept because their shard was full, or the sites' table.
static DROPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

const FRAMES: usize = 20;
const SITES: usize = 1 << 13;

/// A call site: its stack's hash (0: free), the stack, the sampled bytes alive and blocks alive
/// of it, and the sampled bytes ever made by it.
struct Site {
    hash: AtomicU64,
    ready: AtomicBool,
    frames: [AtomicUsize; FRAMES],
    live: AtomicI64,
    blocks: AtomicI64,
    made: AtomicU64,
}

static SITE: [Site; SITES] = [const {
    Site {
        hash: AtomicU64::new(0),
        ready: AtomicBool::new(false),
        frames: [const { AtomicUsize::new(0) }; FRAMES],
        live: AtomicI64::new(0),
        blocks: AtomicI64::new(0),
        made: AtomicU64::new(0),
    }
}; SITES];

const SHARDS: usize = 256;
const SLOTS: usize = 1 << 12;

/// A sampled block alive: its address (0: free), its site and the bytes it stands for, in KiB.
#[derive(Clone, Copy)]
struct Slot {
    at: usize,
    site: u32,
    kib: u32,
}

struct Shard {
    lock: AtomicBool,
    slots: UnsafeCell<[Slot; SLOTS]>,
}

// SAFETY: `slots` is read and written only with `lock` held.
unsafe impl Sync for Shard {}

static SHARD: [Shard; SHARDS] = [const { Shard { lock: AtomicBool::new(false), slots: UnsafeCell::new([Slot { at: 0, site: 0, kib: 0 }; SLOTS]) } }; SHARDS];

fn mix(at: usize) -> usize {
    ((at as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize
}

impl Shard {
    fn with<R>(&self, f: impl FnOnce(&mut [Slot; SLOTS]) -> R) -> R {
        let mut spins = 0u32;
        while self.lock.compare_exchange_weak(false, true, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
            spins += 1;
            if spins % 64 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        // SAFETY: the lock is held.
        let r = f(unsafe { &mut *self.slots.get() });
        self.lock.store(false, std::sync::atomic::Ordering::Release);
        r
    }
}

/// The site of the stack `frames`, made if new; `None` with the table full.
fn site(frames: &[usize]) -> Option<usize> {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &f in frames {
        hash = (hash ^ f as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    let hash = hash | 1;
    let mut i = (hash >> 17) as usize % SITES;
    for _ in 0..SITES {
        let s = &SITE[i];
        match s.hash.compare_exchange(0, hash, Relaxed, Relaxed) {
            Ok(_) => {
                for (k, &f) in frames.iter().enumerate() {
                    s.frames[k].store(f, Relaxed);
                }
                s.ready.store(true, std::sync::atomic::Ordering::Release);
                return Some(i);
            }
            Err(h) if h == hash => return Some(i),
            Err(_) => i = (i + 1) % SITES,
        }
    }
    None
}

#[cfg(windows)]
fn stack(frames: &mut [usize; FRAMES]) -> usize {
    // SAFETY: the buffer holds `FRAMES` pointers; the call walks this thread's own stack.
    unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr().cast(), std::ptr::null_mut()) as usize }
}

#[cfg(not(windows))]
fn stack(_: &mut [usize; FRAMES]) -> usize {
    0
}

fn made(p: *mut u8, size: usize) {
    let class = &CLASSES[(size.max(1).ilog2() as usize).min(47)];
    LIVE[0].fetch_add(size as i64, Relaxed);
    LIVE[1].fetch_add(1, Relaxed);
    class[0].fetch_add(size as i64, Relaxed);
    class[1].fetch_add(1, Relaxed);
    let interval = INTERVAL.load(Relaxed);
    let before = MADE.fetch_add(size as u64, Relaxed);
    if before / interval == (before + size as u64) / interval {
        return;
    }
    let mut frames = [0usize; FRAMES];
    let n = stack(&mut frames);
    let Some(index) = site(&frames[..n]) else {
        DROPPED[1].fetch_add(1, Relaxed);
        return;
    };
    // A block of `size` bytes is sampled about once in `interval / size` times: it stands for `interval` bytes.
    let kib = (size as u64).max(interval).div_ceil(1024).min(u64::from(u32::MAX)) as u32;
    let h = mix(p as usize);
    let kept = SHARD[h % SHARDS].with(|slots| {
        let mut i = (h / SHARDS) % SLOTS;
        for _ in 0..SLOTS {
            if slots[i].at == 0 {
                slots[i] = Slot { at: p as usize, site: index as u32, kib };
                return true;
            }
            i = (i + 1) % SLOTS;
        }
        false
    });
    if !kept {
        DROPPED[0].fetch_add(1, Relaxed);
        return;
    }
    let s = &SITE[index];
    s.live.fetch_add(i64::from(kib), Relaxed);
    s.blocks.fetch_add(1, Relaxed);
    s.made.fetch_add(u64::from(kib), Relaxed);
}

fn freed(p: *mut u8, size: usize) {
    let class = &CLASSES[(size.max(1).ilog2() as usize).min(47)];
    LIVE[0].fetch_sub(size as i64, Relaxed);
    LIVE[1].fetch_sub(1, Relaxed);
    class[0].fetch_sub(size as i64, Relaxed);
    class[1].fetch_sub(1, Relaxed);
    let h = mix(p as usize);
    let found = SHARD[h % SHARDS].with(|slots| {
        let home = |at: usize| (mix(at) / SHARDS) % SLOTS;
        let mut i = (h / SHARDS) % SLOTS;
        for _ in 0..SLOTS {
            if slots[i].at == 0 {
                return None;
            }
            if slots[i].at == p as usize {
                let found = slots[i];
                // The slots after it move back, so that each is still reached from its own first slot.
                let mut hole = i;
                let mut j = (i + 1) % SLOTS;
                while slots[j].at != 0 {
                    let k = home(slots[j].at);
                    let stays = if hole <= j { hole < k && k <= j } else { k <= j || hole < k };
                    if !stays {
                        slots[hole] = slots[j];
                        hole = j;
                    }
                    j = (j + 1) % SLOTS;
                    if j == i {
                        break;
                    }
                }
                slots[hole].at = 0;
                return Some(found);
            }
            i = (i + 1) % SLOTS;
        }
        None
    });
    if let Some(slot) = found {
        let s = &SITE[slot.site as usize];
        s.live.fetch_sub(i64::from(slot.kib), Relaxed);
        s.blocks.fetch_sub(1, Relaxed);
    }
}

// SAFETY: every call goes to the system allocator unchanged; only counted.
unsafe impl GlobalAlloc for HeapProfile {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on.
        let p = unsafe { System.alloc(layout) };
        if ON.load(Relaxed) && !p.is_null() {
            made(p, layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as above.
        let p = unsafe { System.alloc_zeroed(layout) };
        if ON.load(Relaxed) && !p.is_null() {
            made(p, layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if ON.load(Relaxed) {
            freed(p, layout.size());
        }
        // SAFETY: a block this allocator handed out with this layout.
        unsafe { System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let on = ON.load(Relaxed);
        // The old block leaves the table before the system may hand its address to another thread.
        if on {
            freed(p, layout.size());
        }
        // SAFETY: as above.
        let q = unsafe { System.realloc(p, layout, size) };
        if on {
            if q.is_null() {
                made(p, layout.size());
            } else {
                made(q, size);
            }
        }
        q
    }
}

/// Whether the profile is on.
pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

/// Reads the switch: called first in `main`, before the threads start.
pub fn init() {
    let Ok(v) = std::env::var("VICTORY_HEAP_PROFILE") else { return };
    let kib = match v.trim().parse::<u64>() {
        Ok(0) | Err(_) => return,
        Ok(1) => 64,
        Ok(kib) => kib,
    };
    INTERVAL.store(kib << 10, Relaxed);
    ON.store(true, Relaxed);
    tracing::info!("VICTORY_HEAP_PROFILE: our heap is counted, and a call stack sampled every {kib} KiB allocated; a line every 10 s (\"heap profile:\")");
}

/// Our image's range, to tell its addresses as `victory.exe+0x...`.
#[cfg(windows)]
fn image() -> (usize, usize) {
    // SAFETY: the executable's own module, whose headers are mapped while the process lives.
    unsafe {
        let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as usize;
        if base == 0 {
            return (0, 0);
        }
        let pe = base + (base as *const u8).add(0x3C).cast::<u32>().read_unaligned() as usize;
        // SizeOfImage: 56 bytes into the optional header, which follows the 24 bytes of signature and file header.
        let size = (pe as *const u8).add(24 + 56).cast::<u32>().read_unaligned() as usize;
        (base, size)
    }
}

#[cfg(not(windows))]
fn image() -> (usize, usize) {
    (0, 0)
}

/// The profile's lines, every ten seconds (called at each present).
pub(crate) fn tick() {
    if !ON.load(Relaxed) {
        return;
    }
    struct Last {
        at: std::time::Instant,
        live: Vec<i64>,
        bytes: i64,
    }
    static LAST: std::sync::Mutex<Option<Last>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let last = last.get_or_insert_with(|| Last { at: now, live: vec![0; SITES], bytes: 0 });
    if now.duration_since(last.at) < std::time::Duration::from_secs(10) {
        return;
    }
    let seconds = now.duration_since(last.at).as_secs_f64();
    last.at = now;
    // The view table's line with it (its per-frame figures are per second here).
    #[cfg(windows)]
    crate::descriptor::log_views(seconds);
    let mib = |b: i64| b as f64 / 1048576.0;
    let bytes = LIVE[0].load(Relaxed);
    let classes: Vec<String> = CLASSES
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c[0].load(Relaxed), c[1].load(Relaxed)))
        .filter(|c| c.1 >= 8 << 20)
        .map(|(i, b, n)| format!("2^{i}: {:.0} MiB in {n}", mib(b)))
        .collect();
    tracing::info!(
        "heap profile: our heap {:.1} MiB in {} blocks ({:+.1} MiB in {seconds:.0} s, {:+.1} MiB/min); {:.0} MiB made since the start; by size class (8 MiB and more): {}; samples not kept: {} for room, {} for sites",
        mib(bytes),
        LIVE[1].load(Relaxed),
        mib(bytes - last.bytes),
        mib(bytes - last.bytes) * 60.0 / seconds,
        MADE.load(Relaxed) as f64 / 1048576.0,
        classes.join(", "),
        DROPPED[0].load(Relaxed),
        DROPPED[1].load(Relaxed),
    );
    last.bytes = bytes;
    // (index, KiB alive, KiB more than at the last line)
    let mut sites: Vec<(usize, i64, i64)> = Vec::new();
    for (i, s) in SITE.iter().enumerate() {
        if !s.ready.load(std::sync::atomic::Ordering::Acquire) {
            continue;
        }
        let live = s.live.load(Relaxed);
        sites.push((i, live, live - last.live[i]));
        last.live[i] = live;
    }
    let (base, size) = image();
    let say = |what: &str, rank: usize, &(i, live, grown): &(usize, i64, i64)| {
        let s = &SITE[i];
        let frames: Vec<String> = s
            .frames
            .iter()
            .map(|f| f.load(Relaxed))
            .take_while(|f| *f != 0)
            .map(|f| if base != 0 && (base..base + size).contains(&f) { format!("victory.exe+{:#x}", f - base) } else { format!("{f:#x}") })
            .collect();
        tracing::info!(
            "heap profile: {what} {rank}: {:.1} MiB alive ({:+.1} MiB) in {} sampled blocks, {:.0} MiB made: {}",
            live as f64 / 1024.0,
            grown as f64 / 1024.0,
            s.blocks.load(Relaxed),
            s.made.load(Relaxed) as f64 / 1024.0,
            frames.join(" ")
        );
    };
    sites.sort_by_key(|s| std::cmp::Reverse(s.1));
    for (rank, s) in sites.iter().take(12).enumerate() {
        say("holds", rank + 1, s);
    }
    sites.sort_by_key(|s| std::cmp::Reverse(s.2));
    for (rank, s) in sites.iter().take(8).filter(|s| s.2 > 0).enumerate() {
        say("grew", rank + 1, s);
    }
}
