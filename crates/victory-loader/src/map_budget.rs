//! macOS port: the title's time budget for placing map pieces, made larger.
//!
//! The title (the supported build) lets its streaming engine work
//! on map pieces for a set time each frame. The governor at +0x2294750 sets
//! that time (the dword at the engine's +0x166c8, microseconds) every frame
//! while bit 1 of its mode word (+0xab44324) is set: its estimate of the
//! work (96 a piece and 64 an entity placed) divided by a time from the
//! title's clock (the float at +0x78 of the object at +0xab44328, most
//! likely the last frame's time) in units of 33,333 microseconds, kept
//! between 250 and 1250. The engine's stage runner (+0x9d94a0) puts off the
//! map pieces whose requests may wait once the time is spent.
//!
//! On a console that is 7.5 to 37 ms of such work a second. At two frames a
//! second the division brings the budget to the lower limit, 250
//! microseconds a frame: half a millisecond a second, under Rosetta. This
//! may be why map pieces finish loading long after their place was left and
//! why 700 to 2,800 requests wait at every stop of the opening sequence
//!; that is a guess the watch's `streaming` line is
//! there to check.
//!
//! `VICTORY_MAPDATA_BUDGET=<k>` (2 to 200) multiplies the governor's two
//! limits by `k`: four immediates in its code. With 40 the budget is 10 to
//! 50 ms a frame. What it changes in the title: more of a frame's time may
//! go into placing map pieces before the rest is put off, so frames in
//! which much is placed get longer by up to the larger budget. Nothing else
//! is touched. Not tried in the game yet.
//!
//! Where it patches: the profile's `[map_budget]`
//! (`victory_game::profile::MapBudget`), else [`built_in`]; either is
//! checked to hold the limits where it says ([`fits`]) and compared with the
//! image before anything is written.
//!
//! Only offsets and short byte patterns of the build are stored here
//! (docs/asset-policy.md).

/// The switch.
pub const SWITCH: &str = "VICTORY_MAPDATA_BUDGET";

/// The governor's limits: `mov ecx, 1250; cmp eax, 1250; mov edi, 250;
/// cmovb ecx, eax; cmp ecx, 251; cmovae edi, ecx; mov [rsi + 0x50], edi`.
const SITE: u32 = 0x0229_4814;
const SITE_BYTES: [u8; 30] = [
    0xb9, 0xe2, 0x04, 0x00, 0x00, 0x3d, 0xe2, 0x04, 0x00, 0x00, 0xbf, 0xfa, 0x00, 0x00, 0x00, 0x0f, 0x42, 0xc8,
    0x81, 0xf9, 0xfb, 0x00, 0x00, 0x00, 0x0f, 0x43, 0xf9, 0x89, 0x7e, 0x50,
];
/// Where the four immediates are in the site: the upper limit twice, the
/// lower limit, and the lower limit plus one.
const UPPER_AT: [usize; 2] = [1, 6];
const LOWER_AT: usize = 11;
const ABOVE_LOWER_AT: usize = 20;
const UPPER: u32 = 1250;
const LOWER: u32 = 250;

/// The governor's site, its bytes, and where its immediates are in them:
/// the upper limit (one or more times), the lower limit, the lower limit
/// plus one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub site: u32,
    pub bytes: Vec<u8>,
    pub upper_at: Vec<usize>,
    pub lower_at: usize,
    pub above_lower_at: usize,
    pub upper: u32,
    pub lower: u32,
}

/// The table of the build this was written for.
pub fn built_in() -> Table {
    Table {
        site: SITE,
        bytes: SITE_BYTES.to_vec(),
        upper_at: UPPER_AT.to_vec(),
        lower_at: LOWER_AT,
        above_lower_at: ABOVE_LOWER_AT,
        upper: UPPER,
        lower: LOWER,
    }
}

/// Whether `table`'s bytes hold its limits where it says, so that only the
/// four immediates change, and the largest factor still fits them.
pub fn fits(table: &Table) -> Result<(), &'static str> {
    let dword = |at: usize| Some(u32::from_le_bytes(table.bytes.get(at..at.checked_add(4)?)?.try_into().ok()?));
    if table.upper_at.is_empty() || table.upper_at.iter().any(|&at| dword(at) != Some(table.upper)) {
        return Err("the site does not hold the upper limit where the table says");
    }
    if dword(table.lower_at) != Some(table.lower) || dword(table.above_lower_at) != Some(table.lower.wrapping_add(1)) {
        return Err("the site does not hold the lower limit where the table says");
    }
    if table.upper.checked_mul(200).is_none() || table.lower.checked_mul(200).and_then(|l| l.checked_add(1)).is_none() {
        return Err("the limits times 200 do not fit their immediates");
    }
    Ok(())
}

/// The factor the switch's value asks for; `None` leaves the title as it is
/// (unset, 0, 1 or not a number from 2 to 200).
pub fn wanted(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok().filter(|k| (2..=200).contains(k))
}

/// The site's bytes with both limits multiplied by `k` (a table that
/// [`fits`], `k` up to 200).
fn scaled(table: &Table, k: u32) -> Vec<u8> {
    let mut bytes = table.bytes.clone();
    let mut put = |at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    for &at in &table.upper_at {
        put(at, table.upper * k);
    }
    put(table.lower_at, table.lower * k);
    put(table.above_lower_at, table.lower * k + 1);
    bytes
}

/// Multiplies the governor's limits of the image mapped at `base`, where
/// `table` names them, by `k` (2 to 200, [`wanted`]). Before any title thread
/// runs. Says why if it does not.
#[cfg(windows)]
pub fn patch(base: u64, k: u32, table: &Table) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    fits(table)?;
    if !(2..=200).contains(&k) {
        return Err("the factor is not 2 to 200");
    }
    let site = (base + u64::from(table.site)) as *mut u8;
    // SAFETY: the image is mapped and the site is inside its code (the
    // profile's checked, the built-in table this build's).
    if unsafe { std::slice::from_raw_parts(site, table.bytes.len()) } != &table.bytes[..] {
        return Err("not the build it was written for (bytes differ)");
    }
    let bytes = scaled(table, k);
    let mut old = 0;
    // SAFETY: the site is the title's code, made writable for the write,
    // before any title thread runs; only four immediates change.
    unsafe {
        if VirtualProtect(site as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err("The title's code could not be made writable");
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), site, bytes.len());
        VirtualProtect(site as *const _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_takes_two_to_two_hundred() {
        assert_eq!(wanted(Some("40")), Some(40));
        assert_eq!(wanted(Some(" 2 ")), Some(2));
        assert_eq!(wanted(Some("200")), Some(200));
        for off in [None, Some(""), Some("0"), Some("1"), Some("201"), Some("-4"), Some("on")] {
            assert_eq!(wanted(off), None, "{off:?}");
        }
    }

    /// The site holds the limits where the offsets say.
    #[test]
    fn the_site_has_the_limits() {
        let dword = |at: usize| u32::from_le_bytes(SITE_BYTES[at..at + 4].try_into().unwrap());
        assert_eq!((SITE_BYTES[0], dword(UPPER_AT[0])), (0xb9, UPPER), "mov ecx, 1250");
        assert_eq!((SITE_BYTES[5], dword(UPPER_AT[1])), (0x3d, UPPER), "cmp eax, 1250");
        assert_eq!((SITE_BYTES[10], dword(LOWER_AT)), (0xbf, LOWER), "mov edi, 250");
        assert_eq!((&SITE_BYTES[18..20], dword(ABOVE_LOWER_AT)), (&[0x81, 0xf9][..], LOWER + 1), "cmp ecx, 251");
        assert_eq!(fits(&built_in()), Ok(()));
    }

    /// A table whose offsets do not hold its limits is refused.
    #[test]
    fn a_table_that_misplaces_the_limits_does_not_fit() {
        let mut moved = built_in();
        moved.lower_at += 1;
        assert!(fits(&moved).unwrap_err().contains("lower"));
        let mut other = built_in();
        other.upper = 1000;
        assert!(fits(&other).unwrap_err().contains("upper"));
        let mut outside = built_in();
        outside.upper_at.push(28);
        assert!(fits(&outside).is_err());
        let mut none = built_in();
        none.upper_at.clear();
        assert!(fits(&none).is_err());
    }

    #[test]
    fn only_the_four_immediates_change() {
        let table = built_in();
        let bytes = scaled(&table, 40);
        let dword = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(dword(UPPER_AT[0]), 50_000);
        assert_eq!(dword(UPPER_AT[1]), 50_000);
        assert_eq!(dword(LOWER_AT), 10_000);
        assert_eq!(dword(ABOVE_LOWER_AT), 10_001);
        let changed: Vec<usize> = (0..bytes.len()).filter(|&i| bytes[i] != SITE_BYTES[i]).collect();
        assert!(changed.iter().all(|&i| {
            [UPPER_AT[0], UPPER_AT[1], LOWER_AT, ABOVE_LOWER_AT].iter().any(|&at| (at..at + 4).contains(&i))
        }));
        assert_eq!(scaled(&table, 1), SITE_BYTES);
        // The largest factor still fits the immediates.
        assert_eq!(u32::from_le_bytes(scaled(&table, 200)[1..5].try_into().unwrap()), 250_000);
    }
}
