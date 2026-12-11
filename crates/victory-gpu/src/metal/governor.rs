//! mac (`VICTORY_METAL_GOVERNOR=1`, off unless set): the Metal device's
//! memory as one budget for the layer, looked at once a frame, with
//! something done before the limit is reached.
//!
//! The idea and the figures: the system's budget and the use are asked once
//! a frame and held, the layer aims to stay under a target of the budget
//! less a sixteenth of it (at least 256 MiB), and what can give gives first
//! when the use nears it. On Metal
//! the budget is the working set macOS recommends for the device
//! (`recommendedMaxWorkingSetSize`, 17.8 GiB on a 24 GB Mac) and the use is
//! what the device has allocated (`currentAllocatedSize`), both through one
//! new bridge call a frame (tools/macos/metal-bridge.sh, entry 20). macOS
//! does not refuse what goes past the working set either: on a 24 GB M5 Pro
//! two sessions froze in GPU address faults with the device at 17.7 and
//! 17.9 GiB of 17.8.
//!
//! **Past the target** ([`Figures::over`]):
//! - the textures no heap slot shows go, the longest unused first, until
//!   what was let go covers the excess (`super::texture::evict_unused`,
//!   which otherwise waits for 256 MiB of them or 3 GiB of textures), and
//!   the pass runs every [`EVICT_EVERY`] frames instead of every 15. Their
//!   room in the texture heaps is what the next textures take, so the heaps
//!   do not grow for them;
//! - the render targets `VICTORY_METAL_TARGET_EVICT` already lets go are
//!   looked for in the same passes, so as often;
//! - the bridge gives every empty heap back at once, as it does above
//!   `VICTORY_METAL_BUDGET_GB`.
//!
//! A texture made between two looks is counted with the use ([`growing`]),
//! as heaps that grew would be counted: a load makes
//! hundreds, and the pass is asked for before the next look says so.
//!
//! **Before a change that makes the title reset its frame**
//! ([`reset_refusal`], asked by the settings menu for its rows marked "now,
//! resets" and the upscaler's mode): the title then has its old and its new
//! render targets together, which took 1.4 to 1.8 GiB in the sessions
//! measured, and the two that froze had less. With less than
//! [`RESET_ROOM`] between the use and the target the change is refused and
//! the menu says so.
//!
//! Nothing here moves the title's own demand: that is its stream budget
//! (`VICTORY_STREAM_BUDGET`). Not implemented: classes of pools
//! and the account behind them, the kept mip textures and
//! the placement of copies in the PC's memory, which have no counterpart
//! on this line.
//!
//! `VICTORY_METAL_GOVERNOR_GB=<GiB>` names a lower budget for the run:
//! the lower of it and the system's holds. For a
//! run that is to behave as a Mac with less memory.
//! `VICTORY_METAL_GOVERNOR_EVICT_AGE=<frames>` sets a shorter minimum age
//! for unused textures when reclamation is needed to reach the target.
//! `VICTORY_METAL_RESET_ROOM_MB=<MiB>` is the room a reset needs.
//!
//! One line a minute says the budget, the target, the use and what was let
//! go ([`line`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The room under the target a frame reset of the title's needs, unless
/// `VICTORY_METAL_RESET_ROOM_MB` says another: old and new render targets
/// together.
const RESET_ROOM: u64 = 1536 << 20;
/// Past the target the eviction pass runs every so many frames.
const EVICT_EVERY: u64 = 5;
/// How often the line is said.
const LINE_EVERY: Duration = Duration::from_secs(60);

/// The device's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Figures {
    /// The budget: the system's, or the run's where that is lower.
    pub(crate) budget: u64,
    /// The working set macOS recommends for the device.
    pub(crate) system: u64,
    /// What the device has allocated.
    pub(crate) used: u64,
}

impl Figures {
    /// With a budget of `asked` bytes named for the run (0: none).
    fn new(system: u64, used: u64, asked: u64) -> Figures {
        Figures { budget: if asked == 0 { system } else { system.min(asked) }, system, used }
    }

    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The bytes the use is past the target by, with `grown` more since
    /// the look; 0 at or under it.
    pub(crate) fn over(&self, grown: u64) -> u64 {
        (self.used + grown).saturating_sub(self.target())
    }

    /// The bytes between the use and the target; 0 at or past it.
    pub(crate) fn room(&self) -> u64 {
        self.target().saturating_sub(self.used)
    }
}

/// A number of the environment's in a unit of `unit` bytes (`"12.5"` GiB,
/// `"1536"` MiB), in bytes; 0 for none, nothing or what is no number.
fn bytes_of(value: Option<&str>, unit: u64) -> u64 {
    match value.and_then(|v| v.trim().parse::<f64>().ok()) {
        Some(n) if n.is_finite() && n > 0.0 => (n * unit as f64) as u64,
        _ => 0,
    }
}

/// Whether the governor is on (read once, and said).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_GOVERNOR");
        if on {
            let asked = asked();
            tracing::info!(
                "VICTORY_METAL_GOVERNOR: the device's memory is looked at once a frame; past a target of the budget less \
                 a sixteenth, unused textures and the reset's old render targets go and empty heaps are given back; a \
                 change that resets is refused with less than {} MiB of room{}",
                reset_room() >> 20,
                if asked == 0 { String::new() } else { format!("; a budget of {:.1} GiB named for the run (VICTORY_METAL_GOVERNOR_GB)", gib(asked)) }
            );
        }
        on
    })
}

/// The budget named for the run, in bytes; 0: the system's.
fn asked() -> u64 {
    static ASKED: OnceLock<u64> = OnceLock::new();
    *ASKED.get_or_init(|| bytes_of(std::env::var("VICTORY_METAL_GOVERNOR_GB").ok().as_deref(), 1 << 30))
}

/// The room a reset needs.
fn reset_room() -> u64 {
    static ROOM: OnceLock<u64> = OnceLock::new();
    *ROOM.get_or_init(|| match bytes_of(std::env::var("VICTORY_METAL_RESET_ROOM_MB").ok().as_deref(), 1 << 20) {
        0 => RESET_ROOM,
        room => room,
    })
}

/// The last look: the system's working set (0: no look yet) and the use.
static SYSTEM: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
/// The bytes of the textures made since the last look ([`growing`]).
static GROWN: AtomicU64 = AtomicU64::new(0);
/// A texture made since the last look took the use past the target.
static ASKED_PASS: AtomicBool = AtomicBool::new(false);

/// The figures of the last look; `None` before the first, and with the
/// governor off.
pub(crate) fn figures() -> Option<Figures> {
    match SYSTEM.load(Relaxed) {
        0 => None,
        system => Some(Figures::new(system, USED.load(Relaxed), asked())),
    }
}

/// The target as the last look had it (0: none, or the governor off): what
/// another asker of the device's memory hands the bridge so that it does
/// not take the governor's away (`super::poolheap`'s line).
pub(crate) fn target_now() -> u64 {
    figures().map_or(0, |f| f.target())
}

/// The bytes the use is past the target by, with what was made since the
/// look; 0 at or under it, before the first look, and with the governor off.
pub(crate) fn over() -> u64 {
    figures().map_or(0, |f| f.over(GROWN.load(Relaxed)))
}

/// Shorter retention while reclaiming bytes toward the governor's target.
/// Zero, an unset value and longer ages keep the regular retention.
pub(crate) fn eviction_age(min_age: u64) -> u64 {
    static AGE: OnceLock<Option<u64>> = OnceLock::new();
    let configured = *AGE.get_or_init(|| {
        let age = std::env::var("VICTORY_METAL_GOVERNOR_EVICT_AGE")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|&age| age > 0)?;
        tracing::info!(age, "VICTORY_METAL_GOVERNOR_EVICT_AGE: minimum age for textures reclaimed toward the budget");
        Some(age)
    });
    configured.map_or(min_age, |age| age.min(min_age))
}

/// A texture of `bytes` is made in the texture heaps: counted with the
/// use until the next look, and past the target the eviction pass is asked
/// for at the next frame.
pub(crate) fn growing(bytes: u64) {
    if !on() {
        return;
    }
    let grown = GROWN.fetch_add(bytes, Relaxed) + bytes;
    if figures().is_some_and(|f| f.over(grown) > 0) {
        ASKED_PASS.store(true, Relaxed);
    }
}

// What was done since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Textures let go for the target that the fixed thresholds would have
/// kept, and their bytes.
pub(crate) const TEXTURES: usize = 2;
pub(crate) const TEXTURE_BYTES: usize = 3;
/// Render targets released in a pass run past the target, and their bytes.
pub(crate) const TARGETS: usize = 4;
pub(crate) const TARGET_BYTES: usize = 5;
const PASSES: usize = 6;
const REFUSED: usize = 7;
const COUNTS: usize = 8;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// When the line was last said, the bridge's count of heap bytes given
/// back then, and the highest use since.
struct Said {
    at: Option<Instant>,
    pruned: u64,
    peak: u64,
}

static SAID: std::sync::Mutex<Said> = std::sync::Mutex::new(Said { at: None, pruned: 0, peak: 0 });

/// Once a frame, at its present (`super::memory::reap`): asks the bridge
/// for the device's memory and holds it. True when the eviction pass is to
/// run in this frame for the target's sake.
pub(crate) fn look(frame: u64) -> bool {
    if !on() {
        return false;
    }
    let Some(m) = super::metal() else { return false };
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let due = said.at.is_none_or(|at| at.elapsed() >= LINE_EVERY);
    // The target as the last look had it: the bridge gives empty heaps back above it.
    let target = figures().map_or(0, |f| f.target());
    let memory = m.memory(target, due);
    if memory.working_set == 0 {
        return false;
    }
    SYSTEM.store(memory.working_set, Relaxed);
    USED.store(memory.allocated, Relaxed);
    GROWN.store(0, Relaxed);
    let f = Figures::new(memory.working_set, memory.allocated, asked());
    said.peak = said.peak.max(f.used);
    add(LOOKS, 1);
    let over = f.over(0) > 0;
    if over {
        add(LOOKS_OVER, 1);
    }
    if due {
        if said.at.is_some() {
            let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
            tracing::info!("{}", line(f, said.peak, memory.pruned.saturating_sub(said.pruned), &counts, &memory));
        }
        *said = Said { at: Some(Instant::now()), pruned: memory.pruned, peak: f.used };
    }
    drop(said);
    let pass = (over || ASKED_PASS.load(Relaxed)) && frame.is_multiple_of(EVICT_EVERY);
    if pass {
        ASKED_PASS.store(false, Relaxed);
        add(PASSES, 1);
    }
    pass
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// The line: the figures now, the highest use since the last line, and
/// what was done since it (`counts`, and `pruned` bytes of empty heaps the
/// bridge gave back).
fn line(f: Figures, peak: u64, pruned: u64, counts: &[u64; COUNTS], pools: &super::bridge::MemoryArgs) -> String {
    let mib = |b: u64| b >> 20;
    format!(
        "metal memory governor: target {:.2} of a budget of {:.2} GiB{}, the use {:.2} GiB, {} it by {} MiB, the highest \
         since the last line {:.2}; since the last line: {} of {} looks over the target, {} eviction passes for it, {} \
         unused textures let go for it ({} MiB), {} render targets released in those passes ({} MiB), {} MiB of empty \
         heaps given back, {} changes that reset refused; heaps now: textures {} MiB ({} used), render targets {} MiB \
         ({} used), buffers {} MiB ({} used)",
        gib(f.target()),
        gib(f.budget),
        if f.budget < f.system { format!(" (VICTORY_METAL_GOVERNOR_GB; the system's {:.2})", gib(f.system)) } else { String::new() },
        gib(f.used),
        if f.used > f.target() { "over" } else { "under" },
        mib(f.used.abs_diff(f.target())),
        gib(peak),
        counts[LOOKS_OVER],
        counts[LOOKS],
        counts[PASSES],
        counts[TEXTURES],
        mib(counts[TEXTURE_BYTES]),
        counts[TARGETS],
        mib(counts[TARGET_BYTES]),
        mib(pruned),
        counts[REFUSED],
        mib(pools.tex),
        mib(pools.tex_used),
        mib(pools.rt),
        mib(pools.rt_used),
        mib(pools.buf),
        mib(pools.buf_used),
    )
}

/// Why a change that makes the title reset its frame is refused with these
/// figures, where a reset needs `need` bytes of room: `None` with room.
/// One row of the settings menu's panel (74 characters).
fn refusal(f: Figures, need: u64) -> Option<String> {
    (f.room() < need)
        .then(|| format!("Not changed: a reset needs {:.1} GiB of GPU memory and {:.1} are left.", gib(need), gib(f.room())))
}

/// Asked before a change that makes the title reset its frame: `Some` with
/// the reason, for the panel, when the device has too little room for old
/// and new render targets together (module comment); the refusal is said
/// in the log and counted. `None`: go on (also with the governor off, and
/// before the first look).
pub(crate) fn reset_refusal() -> Option<String> {
    if !on() {
        return None;
    }
    let f = figures()?;
    let why = refusal(f, reset_room())?;
    add(REFUSED, 1);
    tracing::warn!(
        used_gib = gib(f.used),
        target_gib = gib(f.target()),
        budget_gib = gib(f.budget),
        room_mib = f.room() >> 20,
        needed_mib = reset_room() >> 20,
        "metal memory governor: a change that makes the title reset its frame is refused: too little room for its old and \
         new render targets together (VICTORY_METAL_GOVERNOR; VICTORY_METAL_RESET_ROOM_MB sets the room asked for)"
    );
    Some(why)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn the_target_is_the_budget_less_a_sixteenth_and_at_least_256_mib() {
        // A 24 GB Mac's working set, 17.8 GiB: a sixteenth is 1.11 GiB.
        let f = Figures::new(17_800 * MIB, 0, 0);
        assert_eq!(f.target(), 17_800 * MIB - 17_800 * MIB / 16);
        // Under 4 GiB a sixteenth is less than the least margin.
        assert_eq!(Figures::new(2 * GIB, 0, 0).target(), 2 * GIB - 256 * MIB);
        assert_eq!(Figures::new(4 * GIB, 0, 0).target(), 4 * GIB - 256 * MIB);
        assert_eq!(Figures::new(100 * MIB, 0, 0).target(), 0);
    }

    #[test]
    fn a_budget_named_for_the_run_holds_only_where_it_is_lower() {
        assert_eq!(Figures::new(16 * GIB, 0, 12 * GIB).budget, 12 * GIB);
        assert_eq!(Figures::new(16 * GIB, 0, 20 * GIB).budget, 16 * GIB);
        assert_eq!(Figures::new(16 * GIB, 0, 0).budget, 16 * GIB);
        assert_eq!(Figures::new(16 * GIB, 0, 12 * GIB).system, 16 * GIB);
    }

    #[test]
    fn over_and_room_are_counted_from_the_target() {
        let f = Figures::new(16 * GIB, 14 * GIB, 0);
        assert_eq!(f.target(), 15 * GIB);
        assert_eq!((f.over(0), f.room()), (0, GIB));
        // What was made since the look counts with the use.
        assert_eq!(f.over(GIB), 0);
        assert_eq!(f.over(GIB + MIB), MIB);
        let f = Figures::new(16 * GIB, 15 * GIB + 300 * MIB, 0);
        assert_eq!((f.over(0), f.room()), (300 * MIB, 0));
    }

    #[test]
    fn the_environments_numbers() {
        assert_eq!(bytes_of(Some("12"), GIB), 12 * GIB);
        assert_eq!(bytes_of(Some(" 12.5 "), GIB), 12 * GIB + 512 * MIB);
        assert_eq!(bytes_of(Some("1536"), MIB), 1536 * MIB);
        for none in [None, Some(""), Some("0"), Some("-3"), Some("many"), Some("NaN"), Some("inf")] {
            assert_eq!(bytes_of(none, GIB), 0, "{none:?}");
        }
    }

    /// The two sessions that froze on a 24 GB M5 Pro (7 December 2026) stood
    /// at 16.1 GiB of a working set of 17.8 before the change of the
    /// upscaler's mode; the scripted scene stands at 14.1.
    #[test]
    fn a_reset_is_refused_without_room_for_it() {
        let need = 1536 * MIB;
        let at = |used_mib: u64| Figures::new(17_800 * MIB, used_mib * MIB, 0);
        let why = refusal(at(16_100), need).expect("16.1 GiB: refused");
        assert_eq!(why, "Not changed: a reset needs 1.5 GiB of GPU memory and 0.6 are left.");
        // One row of the menu's panel, which wraps nothing there.
        assert!(why.len() <= 74, "{} characters", why.len());
        assert_eq!(refusal(at(14_100), need), None);
        // The edge: the room is the need exactly.
        let target = at(0).target();
        assert_eq!(refusal(Figures::new(17_800 * MIB, target - need, 0), need), None);
        assert!(refusal(Figures::new(17_800 * MIB, target - need + 1, 0), need).is_some());
        // Past the target there is no room at all.
        assert!(refusal(at(17_700), need).unwrap().contains("and 0.0 are left"));
    }

    #[test]
    fn the_line_says_what_was_let_go() {
        let f = Figures::new(17_800 * MIB, 16_900 * MIB, 0);
        let mut counts = [0u64; COUNTS];
        counts[LOOKS] = 1500;
        counts[LOOKS_OVER] = 40;
        counts[PASSES] = 8;
        counts[TEXTURES] = 12;
        counts[TEXTURE_BYTES] = 96 * MIB;
        counts[REFUSED] = 1;
        let pools = crate::metal::bridge::MemoryArgs { tex: 2560 * MIB, tex_used: 2400 * MIB, ..Default::default() };
        let line = line(f, 17_000 * MIB, 48 * MIB, &counts, &pools);
        assert!(line.contains("target 16.30 of a budget of 17.38 GiB, the use 16.50 GiB, over it by 212 MiB"), "{line}");
        assert!(line.contains("40 of 1500 looks over the target, 8 eviction passes for it, 12 unused textures let go for it (96 MiB)"), "{line}");
        assert!(line.contains("48 MiB of empty heaps given back, 1 changes that reset refused"), "{line}");
        assert!(line.contains("textures 2560 MiB (2400 used)"), "{line}");
        let named = Figures::new(17_800 * MIB, 10 * GIB, 12 * GIB);
        assert!(super::line(named, 0, 0, &[0; COUNTS], &pools).contains("of a budget of 12.00 GiB (VICTORY_METAL_GOVERNOR_GB; the system's 17.38)"));
    }
}
