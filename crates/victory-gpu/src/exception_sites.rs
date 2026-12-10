//! mac: which exceptions the process takes and where its code takes them
//! (`VICTORY_METAL_EXCEPTIONS=1`; diagnostics, off).
//!
//! Under Wine on Rosetta an exception is costly, and a thread that takes
//! one every few milliseconds is one the sampler (`crate::profile`) leaves
//! alone. The write-fault handler is the first vectored handler, so it sees
//! every exception: with the switch it notes each one's kind and the
//! address of the instruction that took it, in fixed tables of atomics
//! (nothing allocates or locks in a handler). The line that follows the
//! Metal frame summary gives, per frame, the writes to guarded pages, the
//! other access violations and everything else, and the instructions that
//! took the most of each, by image and offset.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// What kind of exception a note is of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// An access violation writing memory (a guarded page, mostly).
    Write = 0,
    /// An access violation reading or executing.
    Access = 1,
    /// Anything else: an illegal instruction, a breakpoint.
    Other = 2,
}

const KINDS: usize = 3;
const SLOTS: usize = 512;
/// How many slots a note looks at before it gives its site up.
const PROBES: usize = 8;

struct Table {
    at: [AtomicUsize; SLOTS],
    count: [AtomicU64; SLOTS],
    code: [AtomicU64; SLOTS],
    total: AtomicU64,
    lost: AtomicU64,
}

impl Table {
    const fn new() -> Table {
        Table {
            at: [const { AtomicUsize::new(0) }; SLOTS],
            count: [const { AtomicU64::new(0) }; SLOTS],
            code: [const { AtomicU64::new(0) }; SLOTS],
            total: AtomicU64::new(0),
            lost: AtomicU64::new(0),
        }
    }

    fn note(&self, at: usize, code: u32) {
        self.total.fetch_add(1, Ordering::Relaxed);
        let start = at.wrapping_mul(0x9e37_79b9_7f4a_7c15_usize) >> 20;
        for probe in 0..PROBES {
            let i = (start + probe) % SLOTS;
            let seen = self.at[i].load(Ordering::Relaxed);
            let ours = seen == at
                || (seen == 0
                    && match self.at[i].compare_exchange(0, at, Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => {
                            self.code[i].store(u64::from(code), Ordering::Relaxed);
                            true
                        }
                        Err(now) => now == at,
                    });
            if ours {
                self.count[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.lost.fetch_add(1, Ordering::Relaxed);
    }

    /// The total, the notes that found no slot, and the sites with their
    /// counts and codes, most first; the counts start again.
    fn take(&self) -> (u64, u64, Vec<(usize, u64, u32)>) {
        let mut sites: Vec<(usize, u64, u32)> = (0..SLOTS)
            .filter_map(|i| {
                let n = self.count[i].swap(0, Ordering::Relaxed);
                (n != 0).then(|| (self.at[i].load(Ordering::Relaxed), n, self.code[i].load(Ordering::Relaxed) as u32))
            })
            .collect();
        sites.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        (self.total.swap(0, Ordering::Relaxed), self.lost.swap(0, Ordering::Relaxed), sites)
    }
}

static TABLES: [Table; KINDS] = [const { Table::new() }; KINDS];

/// The 64 KiB blocks whose guard a write fault opened though no tracker
/// holds the block at that address, by block; a block's code is the bits
/// of [`elsewhere`]'s `kinds`.
static BLOCKS: Table = Table::new();
/// Those faults by what holds the other addresses that show the block: no
/// other address is known, others nothing holds, textures only, host
/// copies only, heaps or several kinds; and the other addresses in all.
static ELSEWHERE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Write faults on a 4 KiB page that trackers' bytes do lie on, by the
/// length of the shortest tracker there: under 4 KiB, under 64 KiB, under
/// 1 MiB, more; where the rule did not hold (another kind of tracker, an
/// armed page); and the trackers on the page in all.
static COVERED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A write fault on a 4 KiB page that `trackers` trackers' bytes lie on,
/// the shortest of them `shortest` bytes long (0: the rule did not hold
/// there). From the handler.
pub(crate) fn covered(shortest: usize, trackers: usize) {
    let i = match shortest {
        0 => 4,
        1..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    };
    COVERED[i].fetch_add(1, Ordering::Relaxed);
    COVERED[5].fetch_add(trackers as u64, Ordering::Relaxed);
}

/// A write fault opened the guard of the block at `at`, which no tracker
/// holds there: `kinds` the bits (`1 << nmt_pages::Kind`) of the trackers
/// holding the `others` other addresses that show it. From the handler.
pub(crate) fn elsewhere(at: usize, kinds: u8, others: usize) {
    let i = match (others, kinds) {
        (0, _) => 0,
        (_, 0) => 1,
        (_, 2) => 2,
        (_, 1) => 3,
        _ => 4,
    };
    ELSEWHERE[i].fetch_add(1, Ordering::Relaxed);
    ELSEWHERE[5].fetch_add(others as u64, Ordering::Relaxed);
    BLOCKS.note(at, u32::from(kinds));
}

/// Whether `VICTORY_METAL_EXCEPTIONS` asks for the count.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_EXCEPTIONS");
        if on {
            tracing::info!("VICTORY_METAL_EXCEPTIONS=1: exceptions are counted by kind and by the instruction that took them (exceptions lines)");
        }
        on
    })
}

/// An exception of `kind` and `code` taken by the instruction at `at`.
/// Called from a vectored handler: atomics only.
pub(crate) fn note(kind: Kind, code: u32, at: usize) {
    TABLES[kind as usize].note(at, code);
}

/// The image `at` lies in, as its file's name and the offset in it.
#[cfg(windows)]
fn place(at: usize) -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlPcToFileHeader;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    let mut base = std::ptr::null_mut();
    // SAFETY: a lookup in the loader's list of images; `base` is ours.
    unsafe { RtlPcToFileHeader(at as *const core::ffi::c_void, &mut base) };
    if base.is_null() {
        return format!("{at:#x}");
    }
    let mut name = [0u16; 260];
    // SAFETY: `base` is the base of a loaded image and `name` has room for what it says.
    let len = unsafe { GetModuleFileNameW(base.cast(), name.as_mut_ptr(), name.len() as u32) } as usize;
    let full = String::from_utf16_lossy(&name[..len.min(name.len())]);
    let file = full.rsplit(['\\', '/']).next().unwrap_or("");
    format!("{}+{:#x}", if file.is_empty() { "image" } else { file }, at - base as usize)
}

#[cfg(not(windows))]
fn place(at: usize) -> String {
    format!("{at:#x}")
}

/// One kind's part of the line: its exceptions a frame and its sites.
fn part(name: &str, taken: (u64, u64, Vec<(usize, u64, u32)>), frames: f64, with_code: bool) -> String {
    let (total, lost, sites) = taken;
    let per = |n: u64| n as f64 / frames.max(1.0);
    let mut s = format!("{name} {:.1} a frame at {} instructions", per(total), sites.len());
    if lost != 0 {
        s += &format!(" ({:.1} a frame at ones the table had no room for)", per(lost));
    }
    for (at, n, code) in sites.iter().take(8) {
        if with_code {
            s += &format!(", {} {code:#010x} {:.1}", place(*at), per(*n));
        } else {
            s += &format!(", {} {:.1}", place(*at), per(*n));
        }
    }
    s
}

/// The line for the last `frames` frames, and the counts start again;
/// `None` without the switch.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let [write, access, other] = TABLES.each_ref().map(Table::take);
    let [alone, unheld, textures, copies, mixed, links] = ELSEWHERE.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let (faults, _, blocks) = BLOCKS.take();
    let per = |n: u64| n as f64 / frames.max(1.0);
    let once = blocks.iter().filter(|b| b.1 as f64 <= frames).count();
    let [small, medium, large, huge, unruled, on_page] = COVERED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let covered = small + medium + large + huge;
    let covering = format!(
        "; writes to a 4 KiB page trackers' bytes lie on {:.1} a frame, by the shortest tracker there: under 4 KiB {:.1}, under 64 KiB {:.1}, \
         under 1 MiB {:.1}, more {:.1} ({:.1} trackers a page); another kind of tracker or an armed page {:.1}",
        per(covered),
        per(small),
        per(medium),
        per(large),
        per(huge),
        on_page as f64 / covered.max(1) as f64,
        per(unruled),
    );
    Some(format!(
        "exceptions (VICTORY_METAL_EXCEPTIONS): {}; {}; {}; writes that opened a block no tracker holds at that address {:.1} a frame \
         on {} blocks ({once} of them at most once a frame, the block faulted most {:.1} times a frame): no other address shows the block {:.1}, \
         nothing holds the others {:.1}, textures hold them {:.1}, host copies {:.1}, heaps or several kinds {:.1}; {:.1} other addresses a fault{covering}",
        part("writes to guarded pages", write, frames, false),
        part("other access violations", access, frames, false),
        part("others", other, frames, true),
        per(faults),
        blocks.len(),
        blocks.first().map_or(0.0, |b| per(b.1)),
        per(alone),
        per(unheld),
        per(textures),
        per(copies),
        per(mixed),
        links as f64 / (faults.max(1)) as f64,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_are_counted_and_the_counts_start_again() {
        let t = Table::new();
        for _ in 0..3 {
            t.note(0x1000, 0xc000_001d);
        }
        t.note(0x2000, 0xc000_0005);
        let (total, lost, sites) = t.take();
        assert_eq!((total, lost), (4, 0));
        assert_eq!(sites, vec![(0x1000, 3, 0xc000_001d), (0x2000, 1, 0xc000_0005)]);
        let (total, _, sites) = t.take();
        assert_eq!(total, 0);
        assert!(sites.is_empty(), "a site with no new note is left out");
        t.note(0x2000, 0);
        assert_eq!(t.take().2, vec![(0x2000, 1, 0xc000_0005)], "a site keeps its first code");
    }

    #[test]
    fn a_full_table_counts_what_it_loses() {
        let t = Table::new();
        for at in 1..=4 * SLOTS {
            t.note(at * 64, 0);
        }
        let (total, lost, sites) = t.take();
        assert_eq!(total, 4 * SLOTS as u64);
        assert_eq!(lost + sites.iter().map(|s| s.1).sum::<u64>(), total);
        assert!(lost != 0 && sites.len() <= SLOTS);
    }

    #[test]
    fn the_line_names_each_kind() {
        let s = part("others", (10, 0, vec![(0x1234, 10, 0xc000_001d)]), 5.0, true);
        assert_eq!(s, "others 2.0 a frame at 1 instructions, 0x1234 0xc000001d 2.0");
    }
}
