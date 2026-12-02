//! Condition variable waits that a lost wake cannot hold forever
//! (`VICTORY_CV_SLICES`), for VIctory's own threads.
//!
//! Under Wine on a Mac with CrossOver's MSync (`WINEMSYNC=1`) and every core
//! busy, a wake can be lost: on 30 November 2026 an M1 Max's loading screen
//! stopped for minutes with the title's job workers parked on events a
//! `SetEvent` had been called for (`victory_hle::modules::synch`, which slices
//! the title's own waits). VIctory's threads wait on condition variables
//! (`SleepConditionVariableSRW` under Wine) the same way: the submit worker
//! for work, DirectStorage's lanes for reads, the XAsync queue for tasks, the
//! heap sync's helpers and their caller for each other. A notify lost there
//! stops submissions, reads or the title's async work until something else
//! notifies the same variable, if anything ever does.
//!
//! Every caller here waits in a loop that tests its condition again after
//! each wake (condition variables may wake spuriously anyway), so an extra
//! wake changes nothing but how long a lost one costs. Two ways, by how hot
//! the wait is:
//!
//! - [`wait_watched`], for a condition variable that lives for the whole
//!   process (a static): a plain wait, and one thread of ours
//!   (`victory-cv-watch`) notifies every such variable once a slice. A timed
//!   wait on every call, as first tried, cost the frame ~8 ms on an M1 Max
//!   (122 ms median against 112-114, `m134-a`): under Wine a wait with a
//!   timeout is far dearer than one without, and the submit worker and the
//!   list recorders wait thousands of times a second.
//! - [`wait`], for the rest (objects that come and go): a wait that also ends
//!   after a slice.
//!
//! `VICTORY_CV_SLICES=<ms>` sets the slice (default 50); `0` or `off` leaves
//! every wait plain, with no watcher.

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Condvar, MutexGuard, OnceLock};
use std::time::Duration;

/// The slice, or `None` for plain waits.
pub fn slice() -> Option<Duration> {
    static SLICE: OnceLock<Option<Duration>> = OnceLock::new();
    *SLICE.get_or_init(|| {
        let s = parse(std::env::var("VICTORY_CV_SLICES").ok().as_deref());
        match s {
            Some(d) => tracing::info!(
                slice_ms = d.as_millis() as u64,
                "VICTORY_CV_SLICES: a wake lost in VIctory's own condition variable waits costs at most a slice"
            ),
            None => tracing::info!("VICTORY_CV_SLICES=0: VIctory's own condition variable waits wait for a notify"),
        }
        s
    })
}

/// `VICTORY_CV_SLICES`'s value: unset or unreadable is the default, `0` and
/// `off` are none.
fn parse(value: Option<&str>) -> Option<Duration> {
    const DEFAULT_MS: u64 = 50;
    match value.map(str::trim) {
        None | Some("") => Some(Duration::from_millis(DEFAULT_MS)),
        Some("0" | "off") => None,
        Some(v) => Some(Duration::from_millis(
            v.parse::<u64>().ok().filter(|&ms| ms > 0).unwrap_or(DEFAULT_MS),
        )),
    }
}

/// `cv.wait(guard)` that also returns after a slice. The caller tests its
/// condition again, as after any wake.
pub fn wait<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match slice() {
        Some(s) => match cv.wait_timeout(guard, s) {
            Ok((g, _)) => g,
            Err(e) => e.into_inner().0,
        },
        None => cv.wait(guard).unwrap_or_else(|e| e.into_inner()),
    }
}

/// `cv.wait_while(guard, condition)` made of [`wait`]s: returns once
/// `condition` is false.
pub fn wait_while<'a, T>(
    cv: &Condvar,
    mut guard: MutexGuard<'a, T>,
    mut condition: impl FnMut(&mut T) -> bool,
) -> MutexGuard<'a, T> {
    while condition(&mut *guard) {
        guard = wait(cv, guard);
    }
    guard
}

/// The condition variables [`wait_watched`] has seen, notified once a slice.
const WATCHED_MOST: usize = 32;
static WATCHED: [AtomicPtr<Condvar>; WATCHED_MOST] = [const { AtomicPtr::new(std::ptr::null_mut()) }; WATCHED_MOST];

/// A plain `cv.wait(guard)` on a condition variable that lives as long as
/// the process, which the watcher thread notifies once a slice from now on.
pub fn wait_watched<'a, T>(cv: &'static Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    if slice().is_some() && !watch(cv) {
        // No room left to watch it: a slice-bounded wait instead.
        return wait(cv, guard);
    }
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

/// Puts `cv` among the watched (a few atomic loads once it is), and starts
/// the watcher with the first. False when the table is full.
fn watch(cv: &'static Condvar) -> bool {
    let p = std::ptr::from_ref(cv).cast_mut();
    for slot in &WATCHED {
        let cur = slot.load(Ordering::Acquire);
        if cur == p {
            return true;
        }
        if cur.is_null() {
            match slot.compare_exchange(std::ptr::null_mut(), p, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    start_watcher();
                    return true;
                }
                Err(now) if now == p => return true,
                Err(_) => continue,
            }
        }
    }
    false
}

fn start_watcher() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let Some(every) = slice() else {
            return;
        };
        let made = std::thread::Builder::new()
            .name("victory-cv-watch".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(every);
                    notify_watched();
                }
            });
        if let Err(error) = made {
            tracing::warn!(%error, "could not start the condition variable watcher");
        }
    });
}

/// Notifies every watched condition variable: each waiter looks at its
/// condition again and, if it still holds, waits on.
fn notify_watched() {
    for slot in &WATCHED {
        let p = slot.load(Ordering::Acquire);
        if p.is_null() {
            break;
        }
        // SAFETY: only `&'static Condvar`s are stored.
        unsafe { &*p }.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn the_slice_switch() {
        assert_eq!(parse(None), Some(Duration::from_millis(50)));
        assert_eq!(parse(Some("")), Some(Duration::from_millis(50)));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some(" 2 ")), Some(Duration::from_millis(2)));
        assert_eq!(parse(Some("x")), Some(Duration::from_millis(50)));
    }

    #[test]
    fn a_wait_whose_notify_never_comes_still_sees_the_condition() {
        // The flag is set without a notify, as if the notify were lost.
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let setter = pair.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            *setter.0.lock().unwrap() = true;
        });
        let started = std::time::Instant::now();
        let g = wait_while(&pair.1, pair.0.lock().unwrap(), |done| !*done);
        assert!(*g);
        assert!(started.elapsed() < Duration::from_secs(2));
        t.join().unwrap();
    }

    #[test]
    fn a_watched_wait_whose_notify_never_comes_ends_too() {
        static PAIR: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
        let t = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            *PAIR.0.lock().unwrap() = true;
        });
        let started = std::time::Instant::now();
        let mut g = PAIR.0.lock().unwrap();
        while !*g {
            g = wait_watched(&PAIR.1, g);
        }
        drop(g);
        assert!(started.elapsed() < Duration::from_secs(2));
        t.join().unwrap();
    }

    #[test]
    fn a_notify_still_ends_a_wait() {
        let pair = Arc::new((Mutex::new(0u32), Condvar::new()));
        let other = pair.clone();
        let t = std::thread::spawn(move || {
            *other.0.lock().unwrap() = 7;
            other.1.notify_all();
        });
        let g = wait_while(&pair.1, pair.0.lock().unwrap(), |n| *n != 7);
        assert_eq!(*g, 7);
        t.join().unwrap();
    }
}
