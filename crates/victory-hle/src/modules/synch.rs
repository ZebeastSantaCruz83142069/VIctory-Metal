//! The title's blocking waits (`WaitForSingleObject`, `WaitForSingleObjectEx`,
//! `WaitForMultipleObjects`) made as a run of short waits that each look at
//! the objects again (`VICTORY_WAIT_SLICES`).
//!
//! Grand Theft Auto VI's job pool parks an idle worker on its own event with
//! an infinite `WaitForSingleObject` (title+0x221c3bd, worker loop
//! +0x221c254) after clearing its "awake" flag and looking at the queue once
//! more; whoever queues a job sets that flag and calls `SetEvent`
//! (+0x144da4240). That is race-free as long as no `SetEvent` is lost. On an
//! M1 Max under CrossOver's MSync (`WINEMSYNC=1`) with every core busy, the
//! loading screen stopped for 80 s to 5 min at a time (2026-11-30): every one
//! of the title's 50 threads was in a wait, none ran, 15 pool workers were
//! parked, and a job worker polled (`Sleep(1)`, +0x3a158a9) for a job that
//! no thread ran; the streaming engine's counts stood still until something
//! else queued a job and woke a worker. With the waits in slices, a wake that
//! never arrives costs one slice: the next one finds the event set.
//!
//! A slice is a full wait on the same objects with a shorter timeout, so what
//! the title sees is unchanged: the same return values (an object's index,
//! `WAIT_ABANDONED_0 + i`, `WAIT_IO_COMPLETION` for an alertable wait an APC
//! ended, `WAIT_FAILED`), and `WAIT_TIMEOUT` only once its own timeout has
//! passed. Waits no longer than a slice go to the host as they are.
//!
//! `VICTORY_WAIT_SLICES=<ms>` sets the slice (default 50); `0` or `off`
//! leaves the title's waits to the host.
#![allow(non_snake_case)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use crate::HleModule;
#[cfg(windows)]
use crate::hle_export;

type Handle = *mut core::ffi::c_void;

const INFINITE: u32 = u32::MAX;
const WAIT_TIMEOUT: u32 = 0x102;

/// The slice length in milliseconds, or `None` when the waits go to the host
/// as they are.
fn slice_ms() -> Option<u32> {
    static SLICE: OnceLock<Option<u32>> = OnceLock::new();
    *SLICE.get_or_init(|| parse_slice(std::env::var("VICTORY_WAIT_SLICES").ok().as_deref()))
}

/// `VICTORY_WAIT_SLICES`'s value: unset or unreadable is the default, `0`
/// and `off` are none.
fn parse_slice(value: Option<&str>) -> Option<u32> {
    const DEFAULT: u32 = 50;
    match value.map(str::trim) {
        None | Some("") => Some(DEFAULT),
        Some("0" | "off") => None,
        Some(v) => Some(v.parse::<u32>().ok().filter(|&ms| ms > 0).unwrap_or(DEFAULT)),
    }
}

/// Whether the title's waits are sliced (the module is registered only then).
pub(crate) fn serving() -> bool {
    let on = slice_ms();
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| match on {
        Some(ms) => tracing::info!(
            slice_ms = ms,
            "VICTORY_WAIT_SLICES: the title's blocking waits look at their objects again every slice"
        ),
        None => tracing::info!("VICTORY_WAIT_SLICES=0: the title's blocking waits go to the host"),
    });
    on.is_some()
}

/// Sliced waits that ended in a slice after one or more timed out; of them,
/// those whose object was already signalled as the slice began (a wake the
/// previous slice did not get).
static LONG: AtomicU64 = AtomicU64::new(0);
static RESCUED: AtomicU64 = AtomicU64::new(0);

/// Runs `wait(ms)` as slices of at most `slice` ms until it returns
/// something other than `WAIT_TIMEOUT` or `ms` has passed.
fn sliced(ms: u32, slice: u32, wait: impl Fn(u32) -> u32) -> u32 {
    if ms <= slice {
        return wait(ms);
    }
    let start = std::time::Instant::now();
    let mut timed_out = 0u32;
    loop {
        let this = if ms == INFINITE {
            slice
        } else {
            let gone = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);
            if gone >= ms {
                return WAIT_TIMEOUT;
            }
            (ms - gone).min(slice)
        };
        let began = std::time::Instant::now();
        let r = wait(this);
        if r != WAIT_TIMEOUT {
            if timed_out > 0 {
                note(began.elapsed() < std::time::Duration::from_micros(500));
            }
            return r;
        }
        timed_out = timed_out.saturating_add(1);
    }
}

/// Counts a sliced wait that outlasted a slice, and says the counts now and
/// then.
fn note(at_once: bool) {
    let long = LONG.fetch_add(1, Ordering::Relaxed) + 1;
    let rescued = if at_once {
        RESCUED.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        RESCUED.load(Ordering::Relaxed)
    };
    if at_once && rescued.is_power_of_two() {
        tracing::info!(
            rescued,
            long,
            "VICTORY_WAIT_SLICES: a title wait found its object signalled as a new slice began (a wake the slice before did not get)"
        );
    }
}

#[cfg(windows)]
mod host {
    pub(super) use windows_sys::Win32::System::Threading::{
        WaitForMultipleObjectsEx, WaitForSingleObjectEx,
    };
}

#[cfg(windows)]
pub extern "system" fn WaitForSingleObjectEx(handle: Handle, ms: u32, alertable: i32) -> u32 {
    // SAFETY (every host call here): the title's own arguments, passed on.
    let wait = |t| unsafe { host::WaitForSingleObjectEx(handle, t, alertable) };
    match slice_ms() {
        Some(slice) => sliced(ms, slice, wait),
        None => wait(ms),
    }
}

#[cfg(windows)]
pub extern "system" fn WaitForSingleObject(handle: Handle, ms: u32) -> u32 {
    WaitForSingleObjectEx(handle, ms, 0)
}

#[cfg(windows)]
pub extern "system" fn WaitForMultipleObjects(
    count: u32,
    handles: *const Handle,
    all: i32,
    ms: u32,
) -> u32 {
    let wait = |t| unsafe { host::WaitForMultipleObjectsEx(count, handles, all, t, 0) };
    match slice_ms() {
        Some(slice) => sliced(ms, slice, wait),
        None => wait(ms),
    }
}

#[cfg(windows)]
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "synch",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn the_slice_switch() {
        assert_eq!(parse_slice(None), Some(50));
        assert_eq!(parse_slice(Some("")), Some(50));
        assert_eq!(parse_slice(Some("0")), None);
        assert_eq!(parse_slice(Some("off")), None);
        assert_eq!(parse_slice(Some("20")), Some(20));
        assert_eq!(parse_slice(Some("junk")), Some(50));
    }

    /// A wait no longer than a slice is one host wait with the title's own
    /// timeout.
    #[test]
    fn a_short_wait_is_passed_on() {
        let calls = Cell::new(Vec::new());
        let r = sliced(30, 50, |t| {
            let mut v = calls.take();
            v.push(t);
            calls.set(v);
            0
        });
        assert_eq!(r, 0);
        assert_eq!(calls.take(), vec![30]);
        let r = sliced(0, 50, |t| {
            assert_eq!(t, 0);
            WAIT_TIMEOUT
        });
        assert_eq!(r, WAIT_TIMEOUT);
    }

    /// An infinite wait goes on slice after slice until the object is
    /// signalled, and returns what that slice returned.
    #[test]
    fn an_infinite_wait_ends_when_a_slice_does() {
        let n = Cell::new(0);
        let r = sliced(INFINITE, 5, |t| {
            assert_eq!(t, 5);
            n.set(n.get() + 1);
            if n.get() == 4 { 0x80 } else { WAIT_TIMEOUT }
        });
        assert_eq!(r, 0x80, "WAIT_ABANDONED_0 passes through");
        assert_eq!(n.get(), 4);
    }

    /// A finite wait longer than a slice times out once its own time has
    /// passed, with no slice past it.
    #[test]
    fn a_finite_wait_times_out_on_time() {
        let started = std::time::Instant::now();
        let total = Cell::new(0u32);
        let r = sliced(30, 8, |t| {
            assert!(t <= 8);
            total.set(total.get() + t);
            std::thread::sleep(std::time::Duration::from_millis(u64::from(t)));
            WAIT_TIMEOUT
        });
        assert_eq!(r, WAIT_TIMEOUT);
        let gone = started.elapsed().as_millis();
        assert!(gone >= 30, "returned after {gone} ms");
        assert!(total.get() <= 30 + 8, "slices asked for {} ms", total.get());
    }
}
