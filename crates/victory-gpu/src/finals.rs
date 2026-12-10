//! Final ranges of title memory: bytes the title said, through one of its
//! own calls, it will not write until a later call of its own says
//! otherwise (`VICTORY_FINAL_RANGES=1`; off unless set).
//!
//! The table and its rules: a final range has a generation
//! no other range has had; a new event over a final range replaces it; a
//! release ends it; a write of the layer's own ends it before the write.
//! Of two classes only the streamed chunks' is here
//! (`crate::streamed`); the write-combined heap's is not
//! implemented.
//!
//! **The reader on Metal.** A D3D12 backend's readers are its host copies
//! of title memory, which take a final range once per
//! generation. On Metal the title's buffers are read in place and have no
//! copy; what is copied is a texture's levels, detiled into a Metal texture
//! and kept up to date by a tracker of the write watch on its bytes
//! (`crate::metal::texture`). So the reader here is the texture: one whose
//! tracked bytes lie wholly in one final range gets no tracker, is uploaded
//! once per generation, and is not asked about again while the generation
//! stands ([`covering`]). Its pages are then not guarded, and neither are
//! the other addresses that show them, so the title's writes to its own
//! objects beside it stop in no write fault.
//!
//! A remapping of the runtime's over a final range gives it a
//! new generation ([`remapped`]), not only a count. Here the title's
//! own pager still runs and maps pool pages under its two windows; a
//! texture read before its window showed the pages would have been uploaded
//! as zeros and held so.
//!
//! `VICTORY_FINAL_RANGES_CHECK=1` checks the title's statement: a texture held at its
//! range's generation has a sampled checksum of its bytes taken again every
//! [`CHECK_EVERY`] frames, and one that differs is counted, said (the first
//! 16) and uploaded.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

/// The switch: textures in final ranges get no tracker.
pub const SWITCH: &str = "VICTORY_FINAL_RANGES";
/// The check's switch.
pub const CHECK_SWITCH: &str = "VICTORY_FINAL_RANGES_CHECK";
/// Frames between two checksums of a texture held final (the check).
pub(crate) const CHECK_EVERY: u64 = 64;

/// Whether textures go by the final ranges.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.load(std::sync::atomic::Ordering::Acquire) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on(SWITCH);
        if on {
            tracing::info!(
                "{SWITCH}=1: a texture whose bytes lie in a streamed chunk the title placed gets no write tracker and is \
                 uploaded once, until the chunk is released or written by the layer"
            );
        }
        on
    })
}

/// Whether textures held final are checksummed again.
pub(crate) fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(CHECK_SWITCH))
}

/// Why final ranges stopped being final (the counts' order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Ended {
    /// A placement over them.
    Replaced = 0,
    /// `xmem_stream_free_single_chunk_q`.
    Released = 1,
    /// `xmem_resource_map_release_q`: a tiny chunk, or a map going back whole.
    ReleasedInMap = 2,
    /// A write of the layer's through the kernel or a view of its own: a
    /// storage or file read (`crate::watch::writing`,
    /// `title_memory_written_pages`).
    Written = 3,
    /// What the GPU wrote, told to the write watch (`notify_written`).
    GpuWrote = 4,
}
const ENDS: usize = 5;

/// Final ranges by start (they never overlap): the end and the generation.
static TABLE: RwLock<BTreeMap<usize, (usize, u64)>> = RwLock::new(BTreeMap::new());
/// How many there are, and the lowest start and highest end any has had:
/// what [`touches`] answers by, with no lock.
static LIVE: AtomicUsize = AtomicUsize::new(0);
static LOW: AtomicUsize = AtomicUsize::new(usize::MAX);
static HIGH: AtomicUsize = AtomicUsize::new(0);
static GENERATION: AtomicU64 = AtomicU64::new(1);

// Counts since the last line.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static ENDED: [AtomicU64; ENDS] = [const { AtomicU64::new(0) }; ENDS];
static ENDED_BYTES: [AtomicU64; ENDS] = [const { AtomicU64::new(0) }; ENDS];
static REMAPPED: AtomicU64 = AtomicU64::new(0);

fn table() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, (usize, u64)>> {
    TABLE.read().unwrap_or_else(|e| e.into_inner())
}

fn table_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, (usize, u64)>> {
    TABLE.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[from, to)` may share a byte with a final range. No lock.
#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    LIVE.load(Relaxed) != 0 && from < HIGH.load(Relaxed) && LOW.load(Relaxed) < to
}

/// The starts of the ranges of `map` sharing a byte with `[from, to)`.
fn overlapping(map: &BTreeMap<usize, (usize, u64)>, from: usize, to: usize) -> Vec<usize> {
    // Ranges do not overlap, so their ends rise with their starts.
    let mut v: Vec<usize> = map.range(..to).rev().take_while(|(_, r)| r.0 > from).map(|(&s, _)| s).collect();
    v.reverse();
    v
}

/// Takes the ranges sharing a byte with `[from, to)` out of `map`, counted
/// under `why`.
fn remove(map: &mut BTreeMap<usize, (usize, u64)>, from: usize, to: usize, why: Ended) {
    for start in overlapping(map, from, to) {
        if let Some((end, _)) = map.remove(&start) {
            ENDED[why as usize].fetch_add(1, Relaxed);
            ENDED_BYTES[why as usize].fetch_add((end - start) as u64, Relaxed);
        }
    }
    LIVE.store(map.len(), Relaxed);
}

/// `[start, end)` is final from now on, with a new generation, in place of
/// any final range it overlaps. Returns the generation.
pub(crate) fn make(start: usize, end: usize) -> u64 {
    let generation = GENERATION.fetch_add(1, Relaxed);
    if start >= end {
        return generation;
    }
    let mut map = table_mut();
    remove(&mut map, start, end, Ended::Replaced);
    map.insert(start, (end, generation));
    LIVE.store(map.len(), Relaxed);
    LOW.fetch_min(start, Relaxed);
    HIGH.fetch_max(end, Relaxed);
    MADE[0].fetch_add(1, Relaxed);
    MADE[1].fetch_add((end - start) as u64, Relaxed);
    generation
}

/// Ends the final ranges sharing a byte with `[from, to)`, counted under
/// `why`; the write lock only if there are any.
pub(crate) fn end(from: usize, to: usize, why: Ended) {
    if !touches(from, to) {
        return;
    }
    if overlapping(&table(), from, to).is_empty() {
        return;
    }
    remove(&mut table_mut(), from, to, why);
}

/// A write of the layer's into title memory `[at, at + len)` is about to be
/// made, or was made through a view of its own: what is final there stops
/// being so, and the write watch covers it as before. An address in the
/// pager's window A is found at its window-B address too.
pub(crate) fn written(at: usize, len: usize, why: Ended) {
    if len == 0 || LIVE.load(Relaxed) == 0 {
        return;
    }
    end(at, at.saturating_add(len), why);
    if let Some(bound) = crate::streamed::alias(at) {
        end(bound, bound.saturating_add(len), why);
    }
}

/// The runtime changed what title memory `[at, at + len)` shows: the final
/// ranges there get a new generation, so what was read of them before is
/// looked at once more (an address in window A at its window-B address too).
pub(crate) fn remapped(at: usize, len: usize) {
    if len == 0 || LIVE.load(Relaxed) == 0 {
        return;
    }
    for at in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let to = at.saturating_add(len);
        if !touches(at, to) || overlapping(&table(), at, to).is_empty() {
            continue;
        }
        let mut map = table_mut();
        for start in overlapping(&map, at, to) {
            if let Some(r) = map.get_mut(&start) {
                r.1 = GENERATION.fetch_add(1, Relaxed);
                REMAPPED.fetch_add(1, Relaxed);
            }
        }
    }
}

/// The generation of the final range that holds all of `[from, to)`, if one
/// does.
pub(crate) fn covering(from: usize, to: usize) -> Option<u64> {
    if from >= to || !touches(from, to) {
        return None;
    }
    let map = table();
    let (_, &(end, generation)) = map.range(..=from).next_back()?;
    (to <= end).then_some(generation)
}

/// The bytes of `[from, to)` that lie in final ranges.
pub(crate) fn covered(from: usize, to: usize) -> usize {
    if from >= to || !touches(from, to) {
        return 0;
    }
    let map = table();
    map.range(..to).rev().take_while(|(_, r)| r.0 > from).map(|(&s, r)| r.0.min(to) - s.max(from)).sum()
}

/// How many final ranges there are now, and their bytes.
pub(crate) fn now() -> (usize, u64) {
    let map = table();
    (map.len(), map.iter().map(|(&s, r)| (r.0 - s) as u64).sum())
}

/// What happened since the last call: ranges made and their bytes; ranges
/// ended and their bytes by [`Ended`]; generations renewed by remappings.
pub(crate) fn take_counts() -> ([u64; 2], [u64; ENDS], [u64; ENDS], u64) {
    (
        std::array::from_fn(|i| MADE[i].swap(0, Relaxed)),
        std::array::from_fn(|i| ENDED[i].swap(0, Relaxed)),
        std::array::from_fn(|i| ENDED_BYTES[i].swap(0, Relaxed)),
        REMAPPED.swap(0, Relaxed),
    )
}

/// Tests: the switch as if set, and the table's turn (it is the process's).
#[cfg(test)]
pub(crate) static TEST_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static TEST_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn clear_for_test() {
    table_mut().clear();
    LIVE.store(0, Relaxed);
    LOW.store(usize::MAX, Relaxed);
    HIGH.store(0, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_is_final_from_its_placement_to_its_release() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        clear_for_test();
        assert_eq!(covering(0x1000, 0x2000), None);
        let g = make(0x1_0000, 0x3_0000);
        assert_eq!(covering(0x1_0000, 0x3_0000), Some(g));
        assert_eq!(covering(0x1_8000, 0x2_0000), Some(g));
        // Not wholly inside: not covered.
        assert_eq!(covering(0x2_8000, 0x3_0001), None);
        assert_eq!(covering(0xF000, 0x1_1000), None);
        assert_eq!(covered(0xF000, 0x1_1000), 0x1000);
        assert_eq!(now(), (1, 0x2_0000));
        end(0x2_F000, 0x4_0000, Ended::Released);
        assert_eq!(covering(0x1_8000, 0x2_0000), None);
        assert_eq!(now(), (0, 0));
    }

    #[test]
    fn a_placement_over_a_final_range_replaces_it_with_a_new_generation() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        clear_for_test();
        let a = make(0x10_0000, 0x10_1000);
        let b = make(0x10_1000, 0x10_2000);
        // The tiny slab hands a range to another resource.
        let c = make(0x10_0800, 0x10_1800);
        assert!(c > b && b > a);
        assert_eq!(covering(0x10_0000, 0x10_0800), None);
        assert_eq!(covering(0x10_0800, 0x10_1800), Some(c));
        assert_eq!(covering(0x10_1800, 0x10_2000), None);
        assert_eq!(now().0, 1);
    }

    #[test]
    fn a_write_of_the_layers_ends_what_it_touches_and_a_remapping_renews_it() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        clear_for_test();
        let a = make(0x20_0000, 0x21_0000);
        let b = make(0x21_0000, 0x22_0000);
        remapped(0x20_F000, 0x1000);
        let a2 = covering(0x20_0000, 0x21_0000).expect("still final");
        assert!(a2 > b && a2 != a);
        assert_eq!(covering(0x21_0000, 0x22_0000), Some(b));
        written(0x21_FFFF, 1, Ended::Written);
        assert_eq!(covering(0x21_0000, 0x22_0000), None);
        assert_eq!(covering(0x20_0000, 0x21_0000), Some(a2));
        // Nothing there: nothing done.
        written(0x30_0000, 0x1000, Ended::Written);
        assert_eq!(now().0, 1);
    }
}
