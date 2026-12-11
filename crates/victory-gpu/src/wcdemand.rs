//! macOS port: the title's write-combined heap, committed as it is used
//! (`VICTORY_WC_HEAP_DEMAND=1`; off unless set).
//!
//! The title commits the whole heap at start
//! (`xmem_init_memtype_heaps`: 1,277 MiB as a Series S, 2,199 MiB as a
//! Series X) and its allocator hands out ranges of it. The allocator keeps
//! its books beside the heap, not in it, and nothing of the title's needs a
//! byte of the heap outside a live allocation.
//!
//! Here every commit of title memory is one Metal buffer over its pages,
//! kept resident: the whole heap was wired from the start, written or not.
//! A count late in a run of the scripted scene (`VICTORY_METAL_ZERO_SCAN`)
//! found 952 of its 1,277 MiB never written.
//!
//! So the heap is only reserved ([`on_demand`], asked by
//! `XMemVirtualAlloc`) and the allocator's entry is detoured (the app's
//! `wc_heap.rs`): what it hands out is committed before the caller has the
//! address ([`allocated`]).
//!
//! It does not commit an allocation's own 4 KiB pages and give them back at
//! the free: a commit here is a Metal buffer and an
//! allocation of the residency set, and a range that runs from one buffer
//! into the next needs a third over both, so the heap is committed in steps
//! of 32 MiB, each once and whole when an allocation first reaches it, and
//! none is given back. The process then holds the steps the title has ever
//! allocated in, not the console's worst case.
//!
//! An access of the heap outside a committed step (none is expected) faults;
//! the handler commits the step and has the instruction run again, and the
//! next allocation wraps it.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE, PAGE_WRITECOPY, VirtualAlloc, VirtualQuery,
};

/// The switch.
pub const SWITCH: &str = "VICTORY_WC_HEAP_DEMAND";

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)`, its only
/// call with these three.
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// What is committed at once.
const STEP: usize = 32 << 20;
/// Steps there are bits for: 8 GiB, above any size the allocator can keep
/// (its offsets are u32).
const WORDS: usize = 4;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// The steps committed, and those of them wrapped for the GPU.
static COMMITTED: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];
static WRAPPED: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];
/// Bytes committed, steps the handler committed, commits the host refused.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The detour on the allocator's entry is in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && (kind, flags, protect) == WC_HEAP
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    if len > WORDS * 64 * STEP {
        // No bits for it: it could not be told what is committed.
        tracing::error!(len, "write-combined heap: larger than this can commit in steps; its pages will fault");
    }
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install();
    tracing::info!(
        "write-combined heap: {} MiB reserved at {base:#x}, committed in steps of {} MiB as the title allocates from it ({SWITCH})",
        len >> 20,
        STEP >> 20
    );
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn has(bits: &[AtomicU64; WORDS], step: usize) -> bool {
    bits.get(step / 64).is_some_and(|w| w.load(Relaxed) & 1 << (step % 64) != 0)
}

/// Sets the step's bit; whether it was clear.
fn set(bits: &[AtomicU64; WORDS], step: usize) -> bool {
    bits.get(step / 64).is_some_and(|w| w.fetch_or(1 << (step % 64), Relaxed) & 1 << (step % 64) == 0)
}

/// The step's range.
fn range(step: usize) -> (usize, usize) {
    let from = RANGE[0].load(Relaxed) + step * STEP;
    (from, (from + STEP).min(RANGE[1].load(Relaxed)))
}

/// Commits the step. No lock: committing a committed page leaves it as it
/// is, so two threads may both do it.
fn commit(step: usize) -> bool {
    if has(&COMMITTED, step) {
        return true;
    }
    let (from, to) = range(step);
    // SAFETY: pages of the heap's reservation.
    if unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
        COUNTS[2].fetch_add(1, Relaxed);
        return false;
    }
    if set(&COMMITTED, step) {
        COUNTS[0].fetch_add((to - from) as u64, Relaxed);
    }
    true
}

/// Commits the step if it is not, and wraps it for the GPU as a commit of
/// The title's is (wrapping what is wrapped already does nothing).
fn ready(step: usize) {
    if has(&WRAPPED, step) {
        return;
    }
    let (from, to) = range(step);
    if !commit(step) {
        let error = std::io::Error::last_os_error();
        tracing::error!(at = format_args!("{from:#x}"), %error, "write-combined heap: a step could not be committed");
        return;
    }
    crate::title_memory_committed(from, to - from);
    if set(&WRAPPED, step) {
        tracing::info!(
            "write-combined heap: {} MiB of {} committed (the step at +{} MiB)",
            COUNTS[0].load(Relaxed) >> 20,
            (RANGE[1].load(Relaxed) - RANGE[0].load(Relaxed)) >> 20,
            step * STEP >> 20
        );
    }
}

/// The allocator object `allocator` handed out `[at, at + len)`: the steps
/// it lies in are committed and wrapped before the caller has the address.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let base = RANGE[0].load(Relaxed);
    let last = (at + len.max(1) - 1).min(RANGE[1].load(Relaxed) - 1);
    for step in (at - base) / STEP..=(last - base) / STEP {
        ready(step);
    }
    // Steps the handler committed are wrapped here, outside it.
    for (word, (committed, wrapped)) in COMMITTED.iter().zip(&WRAPPED).enumerate() {
        let mut left = committed.load(Relaxed) & !wrapped.load(Relaxed);
        while left != 0 {
            ready(word * 64 + left.trailing_zeros() as usize);
            left &= left - 1;
        }
    }
}

/// Bytes of the heap committed, steps the handler committed for an access
/// outside a committed step, and commits the host refused. `None` while
/// the heap is the title's own commit.
pub fn figures() -> Option<[u64; 3]> {
    (RANGE[0].load(Relaxed) != 0).then(|| std::array::from_fn(|i| COUNTS[i].load(Relaxed)))
}

/// Installs the handler for an access of the heap outside a committed
/// step, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let step = (at - RANGE[0].load(Relaxed)) / STEP;
        // SAFETY: a query of an address of the heap's reservation.
        let mut info = unsafe { std::mem::zeroed::<MEMORY_BASIC_INFORMATION>() };
        let asked = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if asked != 0 && info.State == MEM_COMMIT {
            // Committed by now. Another thread's fault committed the step
            // while this one was on its way here: the access is allowed and
            // runs again. Or the page is one the change tracking guards
            // against writes: that fault is its handler's.
            let allowed = what == 0 && info.Protect & PAGE_NOACCESS == 0 || info.Protect & (PAGE_READWRITE | PAGE_WRITECOPY) != 0;
            return if allowed { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
        }
        if !commit(step) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[1].fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = what == 1,
                "write-combined heap: an access outside a committed step, the step committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}
