//! Streamed resources' physical chunks: written once by the loader, final
//! from their placement to their release. The mechanism is `crate::finals`;
//! this module holds what the title's pager says, and the census of what
//! its pool holds (`VICTORY_STREAM_CENSUS=1`).
//!
//! Every streamed resource is placed by its store's place function
//! on the streaming thread, and every place function ends with
//! `xmem_pager_writeback_ranges_if_unaliased_q(map)`: the walk of the map's
//! physical chunks. No place function writes a physical chunk, and no code
//! of the title's was found that writes one afterwards. A chunk goes back
//! through `xmem_stream_free_single_chunk_q(address, size, is_physical)`
//! or, below 0x801 bytes and for a map with a page count, through
//! `xmem_resource_map_release_q`. The front end detours the three
//! (`apps/victory/src/streamed.rs`) and tells this module of each placed
//! physical chunk ([`placed`]) and each released one ([`released`]).
//!
//! The map names a chunk by its address in the pager's CPU window (A); the
//! GPU is given the address in window B (`x - A + B`), and the table holds
//! ranges there ([`Windows::bound`]). Here the title's own
//! pager runs and the windows are two.
//!
//! Not implemented: giving up a placed chunk's pages that hold only
//! loaded textures' bytes, and splitting it into pieces (with the
//! vertex copies' fills). The first needs the textures kept on the card
//! only (`crate::mips`), and its calls would do nothing here: Wine makes
//! `DiscardVirtualMemory` and `MEM_RESET` one `madvise(MADV_DONTNEED)`,
//! which on macOS under Rosetta gave no page back in a test (256 MiB
//! written, the footprint the same after it, the bytes still there), and a
//! pool page is a page of a Metal buffer besides.
//!
//! **The census (ours).** With `VICTORY_STREAM_CENSUS=1` one line follows
//! each Metal frame summary: the title's own count of what its pager has
//! handed out, against its budget; the physical chunks placed now; and of
//! those, the bytes textures lie on (`crate::metal::texture::pool_census`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::finals::Ended;

/// The census's switch.
pub const CENSUS_SWITCH: &str = "VICTORY_STREAM_CENSUS";

/// The pager's windows, as the title's globals hold them at a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// Window A's base (`xmem_pager_cpu_window_A`).
    pub cpu: usize,
    /// The bytes of each window (`xmem_pager_window_size`).
    pub size: usize,
    /// Window B's base (`xmem_pager_gpu_window_B`).
    pub gpu: usize,
}

impl Windows {
    /// The address the GPU is given for title address `at`: moved from
    /// window A to window B; else itself.
    pub(crate) fn bound(&self, at: usize) -> usize {
        if at >= self.cpu && at - self.cpu < self.size { at - self.cpu + self.gpu } else { at }
    }
}

/// Where the title keeps its pager's counts (addresses in its image):
/// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` and the used
/// count's peak, eight bytes each.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    pub used: usize,
    pub budget: usize,
    pub peak: usize,
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// The front end placed the detours; `title` is where the pager's counts
/// are. Call before the title runs.
pub fn arm(title: Title) {
    let _ = TITLE.set(title);
}

/// Whether the census line is wanted.
pub(crate) fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on(CENSUS_SWITCH))
}

/// The windows last told ([`placed`], [`released`]).
static WINDOWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

pub(crate) fn windows() -> Option<Windows> {
    let w = Windows { cpu: WINDOWS[0].load(Relaxed), size: WINDOWS[1].load(Relaxed), gpu: WINDOWS[2].load(Relaxed) };
    (w.size != 0).then_some(w)
}

fn note_windows(w: Windows) {
    if WINDOWS[1].load(Relaxed) == w.size && WINDOWS[0].load(Relaxed) == w.cpu && WINDOWS[2].load(Relaxed) == w.gpu {
        return;
    }
    WINDOWS[0].store(w.cpu, Relaxed);
    WINDOWS[2].store(w.gpu, Relaxed);
    WINDOWS[1].store(w.size, Relaxed);
    tracing::info!(
        cpu = format_args!("{:#x}", w.cpu),
        gpu = format_args!("{:#x}", w.gpu),
        size = format_args!("{:#x}", w.size),
        "streamed chunks: the pager's windows (a chunk's range is kept at its window-B address, which the GPU is given)"
    );
}

/// The window-B address of title address `at` if it lies in window A.
pub(crate) fn alias(at: usize) -> Option<usize> {
    let w = windows()?;
    let bound = w.bound(at);
    (bound != at).then_some(bound)
}

/// The window-B address of `at` if it lies in window A, else `at`.
pub(crate) fn bound(at: usize) -> usize {
    windows().map_or(at, |w| w.bound(at))
}

/// Placements and releases told, and the placed chunks by shape (a block of
/// its own, slots of a small page: the pager's line is 61442 bytes), with
/// their bytes, since the last line.
static TOLD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SHAPES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The title placed a resource whose physical chunks are `chunks` (address
/// in window A as its map names it, bytes): each is final from now on, with
/// a new generation, in place of any final range it overlaps. Called by the
/// front end's detour of `xmem_pager_writeback_ranges_if_unaliased_q`, on
/// the thread whose place constructors ran.
pub fn placed(windows: Windows, chunks: &[(usize, usize)]) {
    note_windows(windows);
    TOLD[0].fetch_add(1, Relaxed);
    for &(title, size) in chunks {
        if title == 0 || size == 0 {
            continue;
        }
        let start = windows.bound(title);
        let Some(end) = start.checked_add(size) else { continue };
        let big = usize::from(size >= 61442);
        SHAPES[big * 2].fetch_add(1, Relaxed);
        SHAPES[big * 2 + 1].fetch_add(size as u64, Relaxed);
        crate::finals::make(start, end);
    }
}

/// Which of the title's releases a [`released`] is.
#[derive(Clone, Copy, Debug)]
pub enum Release {
    /// `xmem_stream_free_single_chunk_q` of a physical chunk.
    Chunk,
    /// A physical chunk of a map `xmem_resource_map_release_q` releases
    /// other than through that function.
    InMap,
}

/// The title gives the physical chunk at `title` (window A), `size` bytes,
/// back to the pager: what is final there stops being so. Called before the
/// title's function runs, so before the range can be handed out again.
pub fn released(windows: Windows, title: usize, size: usize, how: Release) {
    note_windows(windows);
    TOLD[1].fetch_add(1, Relaxed);
    let start = windows.bound(title);
    crate::finals::end(
        start,
        start.saturating_add(size.max(1)),
        match how {
            Release::Chunk => Ended::Released,
            Release::InMap => Ended::ReleasedInMap,
        },
    );
}

/// The census: the chunks the pager has handed out and not taken back, by
/// their address in window A: bytes, and whether physical (the GPU's).
static CHUNKS: std::sync::Mutex<std::collections::BTreeMap<usize, (usize, bool)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn chunks() -> std::sync::MutexGuard<'static, std::collections::BTreeMap<usize, (usize, bool)>> {
    CHUNKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The census: `xmem_pager_alloc_resource_map` handed out a map's chunks
/// (address in window A, bytes, whether physical).
pub fn handed_out(map: &[(usize, usize, bool)]) {
    let mut g = chunks();
    for &(at, size, gpu) in map {
        if at != 0 {
            g.insert(at, (size, gpu));
        }
    }
}

/// The census: `xmem_pager_free_resource_map` takes the chunks at these
/// addresses back.
pub fn taken_back(addresses: &[usize]) {
    let mut g = chunks();
    for at in addresses {
        g.remove(at);
    }
}

/// What a chunk takes of the pool as the pager counts it: a block's bytes
/// on 64 KiB, a small chunk's on 4 KiB slots (at least one).
fn pool_bytes(size: usize) -> u64 {
    if size >= 61442 { (size as u64 + 0xFFFF) & !0xFFFF } else { ((size as u64 + 0xFFF) & !0xFFF).max(0x1000) }
}

/// The census of handed-out chunks against the placed ranges and the
/// textures' first bytes (`starts`, window-B addresses, sorted): MiB of
/// virtual chunks; of physical chunks placed with a texture in them and
/// without; of physical chunks not placed, with and without; and their counts.
fn chunk_census(w: Windows, starts: &[usize]) -> ([f64; 5], [usize; 5]) {
    let (mut bytes, mut counts) = ([0u64; 5], [0usize; 5]);
    for (&at, &(size, gpu)) in chunks().iter() {
        let class = if !gpu {
            0
        } else {
            let from = w.bound(at);
            let to = from.saturating_add(size.max(1));
            let placed = crate::finals::covered(from, to) != 0;
            let i = starts.partition_point(|&s| s < from);
            let textured = starts.get(i).is_some_and(|&s| s < to);
            match (placed, textured) {
                (true, true) => 1,
                (true, false) => 2,
                (false, true) => 3,
                (false, false) => 4,
            }
        };
        bytes[class] += pool_bytes(size);
        counts[class] += 1;
    }
    (bytes.map(|b| b as f64 / 1048576.0), counts)
}

/// The census line (after a Metal frame summary; `frames` since the last).
pub(crate) fn census_line(frames: u64) {
    if !census() && !crate::finals::on() {
        return;
    }
    let mb = |b: u64| b as f64 / 1048576.0;
    let (made, ended, ended_bytes, remapped) = crate::finals::take_counts();
    let told: [u64; 2] = std::array::from_fn(|i| TOLD[i].swap(0, Relaxed));
    let shapes: [u64; 4] = std::array::from_fn(|i| SHAPES[i].swap(0, Relaxed));
    let (now, now_bytes) = crate::finals::now();
    let per = |n: u64| n as f64 / frames.max(1) as f64;
    tracing::info!(
        "streamed chunks: now {now} final ranges, {:.1} MiB; per frame {:.2} placements of {:.2} chunks ({:.3} MiB; \
         since the last line {} blocks {:.1} MiB, {} of slots {:.1} MiB), {:.2} releases; ranges ended per frame by: a \
         placement over them {:.2}, a release {:.2}, a release in a map {:.2}, a write of the layer's {:.2} ({:.1} MiB \
         since the last line), a GPU write {:.2}; {:.2} generations renewed by remappings",
        mb(now_bytes),
        per(told[0]),
        per(made[0]),
        mb(made[1]) / frames.max(1) as f64,
        shapes[2],
        mb(shapes[3]),
        shapes[0],
        mb(shapes[1]),
        per(told[1]),
        per(ended[Ended::Replaced as usize]),
        per(ended[Ended::Released as usize]),
        per(ended[Ended::ReleasedInMap as usize]),
        per(ended[Ended::Written as usize]),
        mb(ended_bytes[Ended::Written as usize]),
        per(ended[Ended::GpuWrote as usize]),
        per(remapped),
    );
    if !census() {
        return;
    }
    let Some(w) = windows() else { return };
    let (used, budget, peak) = TITLE.get().map_or((0, 0, 0), |t| {
        // SAFETY: the title's counters, eight bytes each in its mapped
        // image; read without its lock, for the log.
        unsafe {
            (
                (t.used as *const u64).read_volatile(),
                (t.budget as *const u64).read_volatile(),
                (t.peak as *const u64).read_volatile(),
            )
        }
    });
    let t = crate::metal::texture::pool_census(w);
    tracing::info!(
        "stream pool census ({CENSUS_SWITCH}): the title's pager has handed out {:.0} MiB of a budget of {:.0} (peak \
         {:.0}); physical chunks placed now {:.0} MiB in {now} ranges, so {:.0} MiB handed out is not a placed physical \
         chunk (virtual chunks, small pages' slack, loads under way); textures at addresses in the windows: {} in \
         window B, {} in window A, {} outside both; the bytes their whole chains lie on in the windows {:.0} MiB, of \
         them in placed chunks {:.0} MiB; the bytes of the levels uploaded {:.0} MiB, of them in placed chunks {:.0} \
         MiB; so placed chunks hold {:.0} MiB that no texture lies on; {} of the textures have a tracker, {} lie \
         wholly in one placed chunk by the levels uploaded",
        mb(used),
        mb(budget),
        mb(peak),
        mb(now_bytes),
        mb(used.saturating_sub(now_bytes)),
        t.in_b,
        t.in_a,
        t.outside,
        mb(t.chain_bytes),
        mb(t.chain_final),
        mb(t.level_bytes),
        mb(t.level_final),
        mb(now_bytes.saturating_sub(t.chain_final)),
        t.tracked,
        t.wholly_final,
    );
    let (mib, n) = chunk_census(w, &t.starts);
    tracing::info!(
        "stream pool census, the chunks handed out and not taken back (their pool bytes): virtual chunks {:.0} MiB          ({}); physical chunks placed, with a texture's first byte in them {:.0} MiB ({}), with none {:.0} MiB ({});          physical chunks not placed, with a texture's first byte in them {:.0} MiB ({}), with none {:.0} MiB ({}); all          {:.0} MiB",
        mib[0],
        n[0],
        mib[1],
        n[1],
        mib[2],
        n[2],
        mib[3],
        n[3],
        mib[4],
        n[4],
        mib.iter().sum::<f64>(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_in_window_a_is_bound_in_window_b() {
        let w = Windows { cpu: 0x10_0000_0000, size: 0x4_0000_0000, gpu: 0x20_0000_0000 };
        assert_eq!(w.bound(0x10_0000_0000), 0x20_0000_0000);
        assert_eq!(w.bound(0x13_FFFF_FFFF), 0x23_FFFF_FFFF);
        assert_eq!(w.bound(0x14_0000_0000), 0x14_0000_0000);
        assert_eq!(w.bound(0x20_0000_1000), 0x20_0000_1000);
        assert_eq!(w.bound(0x1000), 0x1000);
    }
}
