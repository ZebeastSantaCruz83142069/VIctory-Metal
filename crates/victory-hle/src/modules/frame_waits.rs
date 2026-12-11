//! macOS port, diagnostics (`VICTORY_FRAME_WAITS=1`; off unless set): where
//! The title's threads stand still, by the place in the title that called.
//!
//! Counts the title's `Sleep` calls by their return address: the title polls with
//! `Sleep` where its render thread ends a frame (a spin on the GPU fence of
//! the frame before) and where one of its pools has run out, and only the
//! place tells those apart. Here the same is done for the title's other
//! waits too (`WaitForSingleObject`, `WaitForSingleObjectEx`,
//! `WaitForMultipleObjects`, `SleepConditionVariableCS`), which are how its
//! threads wait for each other: a sampled profile of a slow stretch showed
//! no thread and not the GPU at its limit, every thread waiting for more
//! than half of each frame, and not for what.
//!
//! With the switch the five imports are bound here instead of to the host;
//! each call is passed on as it is and timed. Every five seconds a line
//! names the places that stood longest: calls, milliseconds a second (of
//! all threads together), the longest call, and how many threads called.
//! Places are offsets in the title's image; nothing of the title is kept.
#![allow(non_snake_case)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::{HleModule, hle_export, runtime};

/// The switch.
pub(crate) const SWITCH: &str = "VICTORY_FRAME_WAITS";

/// Whether the title's waits are counted.
pub(crate) fn on() -> bool {
    std::env::var_os(SWITCH).is_some_and(|v| v != "0")
}

/// The calls counted, by their number in a place's key.
const NAMES: [&str; 5] = ["Sleep", "WaitForSingleObject", "WaitForSingleObjectEx", "WaitForMultipleObjects", "SleepConditionVariableCS"];

/// Places counted apart; the rest share one.
const PLACES: usize = 96;

struct Place {
    /// The call's number in the top byte, the return address's offset in the
    /// title's image below it, plus one (0: free).
    key: AtomicUsize,
    calls: AtomicU64,
    nanos: AtomicU64,
    longest: AtomicU64,
    /// A bit a thread, by its id's low six bits: how many threads called.
    threads: AtomicU64,
}

static COUNTED: [Place; PLACES + 1] = [const {
    Place { key: AtomicUsize::new(0), calls: AtomicU64::new(0), nanos: AtomicU64::new(0), longest: AtomicU64::new(0), threads: AtomicU64::new(0) }
}; PLACES + 1];

fn place(key: usize) -> &'static Place {
    for place in &COUNTED[..PLACES] {
        let at = match place.key.load(Relaxed) {
            0 => place.key.compare_exchange(0, key, Relaxed, Relaxed).err().unwrap_or(key),
            at => at,
        };
        if at == key {
            return place;
        }
    }
    &COUNTED[PLACES]
}

/// Call `call` (its number in [`NAMES`]) made from `caller` took `wait`.
fn counted<R>(call: usize, caller: usize, wait: impl FnOnce() -> R) -> R {
    // An address outside the image is a caller above the title, and reads as one.
    let offset = runtime::main_image().and_then(|base| caller.checked_sub(base)).filter(|&o| o < 1 << 40).unwrap_or(0);
    let place = place((call << 56 | offset) + 1);
    let began = Instant::now();
    let result = wait();
    let nanos = began.elapsed().as_nanos() as u64;
    place.calls.fetch_add(1, Relaxed);
    place.nanos.fetch_add(nanos, Relaxed);
    place.longest.fetch_max(nanos, Relaxed);
    // SAFETY: no arguments.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    place.threads.fetch_or(1 << ((thread >> 2) & 63), Relaxed);
    result
}

/// The line for the last `seconds`, longest standing first.
fn report(seconds: f64) {
    let mut places: Vec<(usize, u64, u64, u64, u32)> = COUNTED
        .iter()
        .filter_map(|p| {
            let calls = p.calls.swap(0, Relaxed);
            let (nanos, longest, threads) = (p.nanos.swap(0, Relaxed), p.longest.swap(0, Relaxed), p.threads.swap(0, Relaxed));
            (calls > 0).then(|| (p.key.load(Relaxed), calls, nanos, longest, threads.count_ones()))
        })
        .collect();
    if places.is_empty() {
        return;
    }
    places.sort_by_key(|p| std::cmp::Reverse(p.2));
    let text: Vec<String> = places
        .iter()
        .take(18)
        .map(|&(key, calls, nanos, longest, threads)| {
            let (call, offset) = (key.wrapping_sub(1) >> 56, key.wrapping_sub(1) & ((1 << 56) - 1));
            let name = NAMES.get(call).copied().unwrap_or("?");
            let at = if key == 0 { "further places".to_owned() } else if offset == 0 { format!("{name} outside the title") } else { format!("{name} +{offset:#x}") };
            format!(
                "{at}: {:.0} calls/s, {:.1} ms/s, longest {:.1} ms, {threads} threads",
                calls as f64 / seconds,
                nanos as f64 / 1e6 / seconds,
                longest as f64 / 1e6
            )
        })
        .collect();
    tracing::info!("title waits, last {seconds:.0} s ({SWITCH}): {}", text.join("; "));
}

/// `Sleep(ms)`: the return address is the place, and it is on the stack only
/// here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

extern "system" fn sleep_from(ms: u32, caller: usize) {
    // SAFETY: the title's call, passed on.
    counted(0, caller, || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) });
}

#[unsafe(naked)]
extern "system" fn WaitForSingleObject(_handle: isize, _ms: u32) -> u32 {
    core::arch::naked_asm!("mov r8, [rsp]", "jmp {from}", from = sym wait_one_from)
}

extern "system" fn wait_one_from(handle: isize, ms: u32, caller: usize) -> u32 {
    // SAFETY: the title's call, passed on.
    counted(1, caller, || unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle as _, ms) })
}

#[unsafe(naked)]
extern "system" fn WaitForSingleObjectEx(_handle: isize, _ms: u32, _alertable: i32) -> u32 {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {from}", from = sym wait_one_ex_from)
}

extern "system" fn wait_one_ex_from(handle: isize, ms: u32, alertable: i32, caller: usize) -> u32 {
    // SAFETY: the title's call, passed on.
    counted(2, caller, || unsafe { windows_sys::Win32::System::Threading::WaitForSingleObjectEx(handle as _, ms, alertable) })
}

/// Four arguments in registers: the place goes on the stack as a fifth, in a
/// frame of this function's own (no unwind data: a stack walk from inside the
/// wait ends here).
#[unsafe(naked)]
extern "system" fn WaitForMultipleObjects(_count: u32, _handles: *const isize, _all: i32, _ms: u32) -> u32 {
    core::arch::naked_asm!(
        "sub rsp, 0x38",
        "mov rax, [rsp + 0x38]",
        "mov [rsp + 0x20], rax",
        "call {from}",
        "add rsp, 0x38",
        "ret",
        from = sym wait_many_from
    )
}

extern "system" fn wait_many_from(count: u32, handles: *const isize, all: i32, ms: u32, caller: usize) -> u32 {
    // SAFETY: the title's call, passed on.
    counted(3, caller, || unsafe { windows_sys::Win32::System::Threading::WaitForMultipleObjects(count, handles.cast(), all, ms) })
}

#[unsafe(naked)]
extern "system" fn SleepConditionVariableCS(_variable: *mut core::ffi::c_void, _section: *mut core::ffi::c_void, _ms: u32) -> i32 {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {from}", from = sym sleep_condition_from)
}

extern "system" fn sleep_condition_from(variable: *mut core::ffi::c_void, section: *mut core::ffi::c_void, ms: u32, caller: usize) -> i32 {
    // SAFETY: the title's call, passed on.
    counted(4, caller, || unsafe { windows_sys::Win32::System::Threading::SleepConditionVariableCS(variable.cast(), section.cast(), ms) })
}

pub(crate) fn module() -> HleModule {
    // The report's thread, for the life of the process.
    let _ = std::thread::Builder::new().name("victory frame waits".into()).spawn(|| {
        let mut last = Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(5));
            let now = Instant::now();
            report(now.duration_since(last).as_secs_f64());
            last = now;
        }
    });
    HleModule {
        name: "frame_waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![
            hle_export!(Sleep),
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(SleepConditionVariableCS),
        ],
    }
}
