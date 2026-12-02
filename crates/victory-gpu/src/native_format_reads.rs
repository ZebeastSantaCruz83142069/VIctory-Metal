//! mac: the recorder's `format reads` reason (`VICTORY_METAL_RECORD`), worked
//! out per bind instead of per shader (docs/metal/COMPATIBILITY.md, "Native
//! compatibility metrics"). Counting only: nothing here changes what runs.
//!
//! The reason used to be a static flag of the shader (`Translated::format`:
//! its console code has a buffer access with a format), so it stopped every
//! list with such a bind whether or not the Mac side served the typed views
//! the bind reads. With `VICTORY_METAL_TYPED=1` each bind is checked slot by
//! slot: the buffer views its shader reads through tables, in the mirror of
//! the heap they lie in ([`slot`]). A typed view whose texture buffer view
//! the Mac side served (the entry names it; a view that needs a fold the
//! shaders do not add stays unfinished, `victory_metal_proto::texel::entry`)
//! clears the reason for that bind; every other typed view keeps it, counted
//! by why ([`FormatBlock`]).
//!
//! What it does not know: which of a shader's buffer views its format
//! accesses read (the translator does not say, so every typed view in a
//! table the shader names must be served); views a shader reaches by
//! indexing the heap itself (counted apart, [`format_bind`]); and whether
//! the served view is resident in the native pass (typed views are not
//! declared with `UseTextures`).
//!
//! Plain std (the Windows glue is in `draw.rs`), so the rules' tests run
//! everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The typed-buffer bit of a buffer entry's metadata (the converter's
/// `kIRTypedBufferOffset`; `native_metal::mirror::TYPED_BUFFER`).
const TYPED_BUFFER: u64 = 1 << 63;
#[cfg(windows)]
const _: () = assert!(TYPED_BUFFER == crate::native_metal::mirror::TYPED_BUFFER);

/// What a heap's mirror entry says about the buffer view in its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// Nothing written: a null or cleared view, memory with no buffer
    /// address, a view past its buffer, or a slot a quick sync path made
    /// without touching the mirror.
    Empty,
    /// An entry that is not a typed buffer's: `{gpuVA, 0, length}` of a raw,
    /// structured or constant buffer, or a texture's.
    Plain,
    /// A typed buffer with its texture buffer view (`textureViewID`).
    Served,
    /// A typed buffer without one: not asked (`VICTORY_METAL_TYPED` off, a
    /// format Metal has no texel format for), refused, or left unfinished
    /// for needing a fold (`VICTORY_METAL_TYPED_FOLD` off).
    Unserved,
}

/// The kind of mirror entry `entry` is (`{gpuVA, textureViewID, metadata}`).
pub(crate) fn slot(entry: &[u64; 3]) -> Slot {
    if *entry == [0; 3] {
        Slot::Empty
    } else if entry[2] & TYPED_BUFFER == 0 {
        Slot::Plain
    } else if entry[1] == 0 {
        Slot::Unserved
    } else {
        Slot::Served
    }
}

/// Why a bind of a shader with format accesses keeps the `format reads`
/// reason (the first its stages hit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FormatBlock {
    /// A buffer read through a root table the title did not set.
    NoTable = 0,
    /// A table outside the bound heaps, or in a heap with no host copy.
    NoHeap = 1,
    /// The heap has no mirror (`VICTORY_METAL_MIRROR` off).
    NoMirror = 2,
    /// A typed view with no texture buffer view ([`Slot::Unserved`]).
    NotServed = 3,
    /// A typed view of memory with no buffer in the registry: its entry is
    /// zero ([`Slot::Empty`]) while the title's view is a typed buffer view.
    NoBuffer = 4,
}

const BLOCKS: usize = 5;
const BLOCK_NAMES: [&str; BLOCKS] = [
    "a buffer in a root table the title did not set",
    "a table outside the bound heaps",
    "a heap with no mirror",
    "a typed view with no texture buffer view",
    "a typed view with no buffer in the registry",
];

/// Binds of shaders with format accesses: all, cleared; of the cleared those
/// of shaders that index the heap themselves (their other views are named by
/// no table and not checked); typed views served in the cleared binds.
static BINDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static BLOCKED: [AtomicU64; BLOCKS] = [const { AtomicU64::new(0) }; BLOCKS];

/// What the per-bind check made of a bind of a shader with format accesses:
/// the typed views it found served, or what stopped it. `bindless`: the
/// bind's shaders index the heap themselves.
pub(crate) fn format_bind(found: Result<usize, FormatBlock>, bindless: bool) {
    BINDS[0].fetch_add(1, Relaxed);
    match found {
        Ok(served) => {
            BINDS[1].fetch_add(1, Relaxed);
            BINDS[2].fetch_add(u64::from(bindless), Relaxed);
            BINDS[3].fetch_add(served as u64, Relaxed);
        }
        Err(why) => {
            BLOCKED[why as usize].fetch_add(1, Relaxed);
        }
    }
}

/// The census line of the per-bind check.
pub(crate) fn line() -> String {
    let n: Vec<u64> = BINDS.iter().map(|c| c.load(Relaxed)).collect();
    let by = BLOCK_NAMES
        .iter()
        .zip(&BLOCKED)
        .map(|(name, c)| format!("{name} {}", c.load(Relaxed)))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "native Metal format-read binds (per-bind check, VICTORY_METAL_TYPED): {} draws and dispatches of shaders with format accesses, {} cleared ({} typed views served in them; {} of them are of shaders that index the heap themselves, whose other views are not checked); stopped by: {by}",
        n[0], n[1], n[3], n[2]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_metal_proto::texel;

    #[test]
    fn an_entry_says_what_the_slot_holds() {
        // Raw, structured and constant buffers: `{gpuVA, 0, length}`.
        assert_eq!(slot(&[0x1000, 0, 256]), Slot::Plain);
        // A texture: `{0, textureViewID, LOD clamp}`.
        assert_eq!(slot(&[0, 77, u64::from(0.0f32.to_bits())]), Slot::Plain);
        assert_eq!(slot(&[0, 77, u64::from((-1.5f32).to_bits())]), Slot::Plain);
        // A typed view with its texture buffer view, with and without a gap.
        assert_eq!(slot(&[0x1000, 77, texel::metadata(256, 0)]), Slot::Served);
        assert_eq!(slot(&[0x1000, 77, texel::metadata(256, 3)]), Slot::Served);
        // The unfinished typed entry: address and typed bit, no texture view.
        assert_eq!(slot(&[0x1000, 0, texel::metadata(256, 0)]), Slot::Unserved);
        assert_eq!(slot(&[0, 0, 0]), Slot::Empty);
    }

    #[test]
    fn a_view_that_needs_a_fold_is_unserved_unless_shaders_add_the_gap() {
        // The Mac side answered with a gap of 3 elements.
        assert_eq!(slot(&texel::entry(0x1000, 77, 3, 256, false)), Slot::Unserved);
        assert_eq!(slot(&texel::entry(0x1000, 77, 3, 256, true)), Slot::Served);
        // No gap: served either way; a refusal (resource 0) never is.
        assert_eq!(slot(&texel::entry(0x1000, 77, 0, 256, false)), Slot::Served);
        assert_eq!(slot(&texel::entry(0x1000, 0, 0, 256, true)), Slot::Unserved);
    }

    #[test]
    fn the_counters_say_what_cleared_and_what_stopped_a_bind() {
        let read = || -> Vec<u64> { BINDS.iter().chain(&BLOCKED).map(|c| c.load(Relaxed)).collect() };
        let before = read();
        format_bind(Ok(3), false);
        format_bind(Ok(0), true);
        format_bind(Err(FormatBlock::NotServed), false);
        format_bind(Err(FormatBlock::NoBuffer), true);
        let d: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
        // Tests run side by side and may add to the same counters: at least.
        assert!(d[0] >= 4 && d[1] >= 2 && d[2] >= 1 && d[3] >= 3);
        assert!(d[4 + FormatBlock::NotServed as usize] >= 1);
        assert!(d[4 + FormatBlock::NoBuffer as usize] >= 1);
        assert!(line().contains("a typed view with no texture buffer view"));
    }
}
