//! mac: the recorder's `immediate writes` reason (`VICTORY_METAL_RECORD`):
//! which memory a bottom-of-pipe value write goes to and what became of the
//! Mac-side buffer over it, counted at record time and logged for the first
//! write into each run of memory (docs/metal/COMPATIBILITY.md, "Native
//! compatibility metrics"). Counting only: nothing here changes what runs.
//!
//! The recorder stops a list for a value write whose destination has no
//! buffer the native side can store through (`native_metal::resolve_buffer`:
//! in the registry *and* answered by the Mac side, which writes 0 for a
//! buffer it refused), while the writes census once counted registry
//! presence alone. [`Dest`] tells the two apart.
//!
//! Plain std (the Windows glue is in `native_metal.rs` and `host.rs`), so the
//! rules' tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Which memory a destination is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    /// Views of a physical section (`xmem` mappings).
    Section = 0,
    /// A committed private region (`VirtualAlloc`).
    Region = 1,
    /// A span over views of several sections.
    Span = 2,
    /// In none of them.
    Unregistered = 3,
}

/// What became of the Mac-side buffer over a destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buffer {
    /// The Mac side answered with a GPU address.
    Answered = 0,
    /// The reply word still holds 0: not answered yet, or refused (the Mac
    /// side writes 0 for both; its stderr names a refusal).
    Waiting = 1,
    /// The reply word holds `VICTORY_METAL_LIFT`'s handshake.
    Lift = 2,
    /// The registry names a buffer the bridge no longer keeps.
    Missing = 3,
}

impl Buffer {
    /// The state a reply word is in (`native_metal::answer`: from
    /// `lift_taken` up is the handshake, 0 nothing yet, else an address).
    pub(crate) fn of_reply(word: u64, lift_taken: u64) -> Buffer {
        match word {
            0 => Buffer::Waiting,
            w if w >= lift_taken => Buffer::Lift,
            _ => Buffer::Answered,
        }
    }
}

/// Where a title range is as far as the native side can tell, and the run of
/// memory around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dest {
    pub(crate) memory: Memory,
    pub(crate) buffer: Buffer,
    /// The canonical buffer's id, if registered.
    pub(crate) id: Option<u32>,
    /// The run (start, length) it lies in, if registered.
    pub(crate) run: Option<(usize, usize)>,
}

impl Dest {
    /// Whether native work can store through it: registered, with a buffer
    /// the Mac side answered.
    pub(crate) fn usable(&self) -> bool {
        self.memory != Memory::Unregistered && self.buffer == Buffer::Answered
    }
}

const MEMORY_NAMES: [&str; 4] = ["section views", "private regions", "spans", "outside the registry"];
const BUFFER_NAMES: [&str; 4] = ["answered", "not answered or refused", "lift handshake", "no buffer kept"];

/// Value writes seen at record time, by destination memory and by what
/// became of the buffer over it.
static WRITES: [[AtomicU64; 4]; 4] = [const { [const { AtomicU64::new(0) }; 4] }; 4];

/// Value writes with no usable Mac-side buffer that were left to the CPU's
/// store after the fence, as timestamps are (`VICTORY_METAL_CPU_WRITES=1`).
static LEFT_TO_CPU: AtomicU64 = AtomicU64::new(0);

/// A value write with no usable Mac-side buffer is left to the CPU's store
/// after the list has run (the host's own, `HostList::defer_write`).
pub(crate) fn left_to_cpu() {
    LEFT_TO_CPU.fetch_add(1, Relaxed);
}

/// The runs of memory a first unusable write was logged for.
static LOGGED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
const LOGGED_MAX: usize = 24;

/// Counts a value write to `[at, at + len)` that went to `dest`, and logs the
/// first unusable write of each run of memory (a refusal on the Mac side's
/// stderr names the run's start), with what `describe` says of the memory
/// (called only then).
pub(crate) fn note(at: usize, len: usize, dest: Dest, describe: impl FnOnce() -> String) {
    WRITES[dest.memory as usize][dest.buffer as usize].fetch_add(1, Relaxed);
    if dest.usable() {
        return;
    }
    let key = dest.run.map_or(at & !0xffff, |r| r.0);
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if logged.len() < LOGGED_MAX && !logged.contains(&key) {
        logged.push(key);
        tracing::info!(
            at = format_args!("{at:#x}"),
            len,
            run_start = format_args!("{key:#x}"),
            run = ?dest.run,
            buffer = ?dest.id,
            "native Metal: a value write with no usable Mac-side buffer (first of its run): {} / {}; Windows: {}",
            MEMORY_NAMES[dest.memory as usize],
            BUFFER_NAMES[dest.buffer as usize],
            describe()
        );
    }
}

/// The census line of the value writes' destinations at record time.
pub(crate) fn line() -> String {
    let count = |m: usize, b: usize| WRITES[m][b].load(Relaxed);
    let by = MEMORY_NAMES
        .iter()
        .enumerate()
        .map(|(m, name)| {
            if m == Memory::Unregistered as usize {
                format!("{name} {}", (0..4).map(|b| count(m, b)).sum::<u64>())
            } else {
                format!("{name} {}", (0..4).map(|b| count(m, b).to_string()).collect::<Vec<_>>().join("/"))
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "native Metal immediate writes at record time (value writes by destination memory; by the Mac-side buffer: {}): {by}; left to the CPU's store after the fence (VICTORY_METAL_CPU_WRITES): {}",
        BUFFER_NAMES.join(" / "),
        LEFT_TO_CPU.load(Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIFT_TAKEN: u64 = u64::MAX - 1;

    #[test]
    fn a_reply_word_is_an_address_nothing_yet_or_the_lift_handshake() {
        assert_eq!(Buffer::of_reply(0, LIFT_TAKEN), Buffer::Waiting);
        assert_eq!(Buffer::of_reply(0x1_0000_0000, LIFT_TAKEN), Buffer::Answered);
        assert_eq!(Buffer::of_reply(LIFT_TAKEN, LIFT_TAKEN), Buffer::Lift);
        assert_eq!(Buffer::of_reply(u64::MAX, LIFT_TAKEN), Buffer::Lift);
    }

    #[test]
    fn a_destination_is_usable_when_registered_and_answered() {
        let d = |memory, buffer| Dest { memory, buffer, id: Some(1), run: Some((0x1000, 0x1000)) };
        assert!(d(Memory::Section, Buffer::Answered).usable());
        assert!(d(Memory::Region, Buffer::Answered).usable());
        assert!(!d(Memory::Region, Buffer::Waiting).usable());
        assert!(!d(Memory::Region, Buffer::Lift).usable());
        assert!(!d(Memory::Section, Buffer::Missing).usable());
        let none = Dest { memory: Memory::Unregistered, buffer: Buffer::Missing, id: None, run: None };
        assert!(!none.usable());
    }

    #[test]
    fn the_line_counts_by_memory_and_buffer_and_a_run_is_logged_once() {
        let dest = Dest {
            memory: Memory::Region,
            buffer: Buffer::Waiting,
            id: Some(9),
            run: Some((0x7000_0000, 0x2330_0000)),
        };
        let at = |d: Dest| WRITES[d.memory as usize][d.buffer as usize].load(Relaxed);
        let before = at(dest);
        let mut described = 0;
        note(0x7000_0100, 8, dest, || {
            described += 1;
            "private".into()
        });
        // Not described again: the run is logged once.
        note(0x7000_0108, 8, dest, || {
            described += 1;
            "private".into()
        });
        assert!(described <= 1);
        assert!(at(dest) >= before + 2);
        left_to_cpu();
        // A usable write is counted and never described.
        let usable = Dest { memory: Memory::Section, buffer: Buffer::Answered, id: Some(2), run: Some((0x1000, 0x1000)) };
        note(0x1000, 8, usable, || unreachable!("a usable write is not logged"));
        let line = line();
        assert!(line.contains("private regions") && line.contains("outside the registry"), "{line}");
        assert!(line.contains("left to the CPU"), "{line}");
        let logged = LOGGED.lock().unwrap();
        assert_eq!(logged.iter().filter(|&&r| r == 0x7000_0000).count(), 1);
    }
}
