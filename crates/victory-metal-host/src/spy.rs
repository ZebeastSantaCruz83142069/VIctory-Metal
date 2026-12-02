//! `VICTORY_METAL_SPY=1`: watches the Metal work D3DMetal does in this
//! process (docs/metal/MIGRATION_PLAN.md, M2 (a)). It swaps in counting
//! versions of the command buffer class's `commit`, `encodeSignalEvent:value:`
//! and `encodeWaitForEvent:value:`. If D3DMetal's fences are Metal events,
//! the native queue can order itself against D3DMetal's on the GPU (waiting
//! for and signalling the same events), instead of through the CPU.
//! Reports every 5 s on stderr (`VICTORY_METAL_SPY=1`). It changes nothing
//! it sees.
//!
//! With the bridge on, the Metal 4 queue hooks also record the latest event
//! each queue signalled, and which queue committed last: the native queue
//! orders itself against D3DMetal's through them (DECISIONS D10;
//! [`latest`], [`queue_wait`]).

use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

type Id = *mut c_void;
type Sel = *const c_void;

unsafe extern "C" {
    fn object_getClass(obj: Id) -> Id;
    fn class_getName(cls: Id) -> *const c_char;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn class_getInstanceMethod(cls: Id, sel: Sel) -> Id;
    fn method_setImplementation(m: Id, imp: *const c_void) -> *const c_void;
}

static COMMITS: AtomicU64 = AtomicU64::new(0);
static SIGNALS: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static LAST_SIGNAL: AtomicU64 = AtomicU64::new(0);
static EVENTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static ORIG: [AtomicUsize; 13] = [const { AtomicUsize::new(0) }; 13];
// Metal 4 queues, and the legacy queue's command buffer factories.
static Q4_COMMITS: AtomicU64 = AtomicU64::new(0);
static Q4_BUFFERS: AtomicU64 = AtomicU64::new(0);
static Q4_SIGNALS: AtomicU64 = AtomicU64::new(0);
static Q4_WAITS: AtomicU64 = AtomicU64::new(0);
static LEGACY_BUFFERS: AtomicU64 = AtomicU64::new(0);
/// The Metal 4 queue that committed last, and each queue's latest signal.
static LAST_QUEUE: AtomicUsize = AtomicUsize::new(0);
static LATEST: Mutex<Option<std::collections::HashMap<usize, (usize, u64)>>> = Mutex::new(None);

/// The Metal 4 queue that committed last, with the event and value it
/// signalled after that (D3DMetal signals after each commit): work waiting
/// for it runs after everything D3DMetal committed there.
pub fn latest() -> Option<(usize, usize, u64)> {
    let q = LAST_QUEUE.load(Relaxed);
    let map = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()?.get(&q).map(|&(e, v)| (q, e, v))
}

/// Makes Metal 4 queue `queue` (D3DMetal's) wait, before its next commit,
/// until `event` reaches `value`.
///
/// # Safety
/// `queue` is a live Metal 4 queue and `event` a live event of its device.
pub unsafe fn queue_wait(queue: usize, event: Id, value: u64) {
    // SAFETY: the original `waitForEvent:value:`, called with its signature.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, u64)>(orig(6))(
            queue as Id,
            sel_registerName(c"waitForEvent:value:".as_ptr()),
            event,
            value,
        )
    }
}

fn orig(k: usize) -> usize {
    ORIG[k].load(Relaxed)
}

extern "C" fn q4_commit(this: Id, sel: Sel, buffers: *const Id, count: usize) {
    Q4_COMMITS.fetch_add(1, Relaxed);
    LAST_QUEUE.store(this as usize, Relaxed);
    Q4_BUFFERS.fetch_add(count as u64, Relaxed);
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, *const Id, usize)>(orig(3))(
            this, sel, buffers, count,
        )
    }
}
extern "C" fn q4_commit_options(this: Id, sel: Sel, buffers: *const Id, count: usize, options: Id) {
    Q4_COMMITS.fetch_add(1, Relaxed);
    LAST_QUEUE.store(this as usize, Relaxed);
    Q4_BUFFERS.fetch_add(count as u64, Relaxed);
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, *const Id, usize, Id)>(orig(4))(
            this, sel, buffers, count, options,
        )
    }
}
extern "C" fn q4_signal(this: Id, sel: Sel, event: Id, value: u64) {
    Q4_SIGNALS.fetch_add(1, Relaxed);
    LAST_SIGNAL.store(value, Relaxed);
    note_event(event);
    LATEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(this as usize, (event as usize, value));
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, u64)>(orig(5))(
            this, sel, event, value,
        )
    }
}
extern "C" fn q4_wait(this: Id, sel: Sel, event: Id, value: u64) {
    Q4_WAITS.fetch_add(1, Relaxed);
    note_event(event);
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, u64)>(orig(6))(
            this, sel, event, value,
        )
    }
}
extern "C" fn legacy_buffer(this: Id, sel: Sel) -> Id {
    LEGACY_BUFFERS.fetch_add(1, Relaxed);
    // SAFETY: as in `commit`.
    unsafe { std::mem::transmute::<usize, extern "C" fn(Id, Sel) -> Id>(orig(7))(this, sel) }
}
extern "C" fn legacy_buffer_unretained(this: Id, sel: Sel) -> Id {
    LEGACY_BUFFERS.fetch_add(1, Relaxed);
    // SAFETY: as in `commit`.
    unsafe { std::mem::transmute::<usize, extern "C" fn(Id, Sel) -> Id>(orig(8))(this, sel) }
}

/// Swaps `swaps` (selector, replacement, slot in `ORIG`) on `object`'s class.
///
/// # Safety
/// Each replacement has its selector's signature and calls `ORIG[slot]`.
unsafe fn swap(object: Id, swaps: &[(&std::ffi::CStr, *const c_void, usize)]) {
    // SAFETY: the caller's contract; runtime calls on a live object's class.
    unsafe {
        let class = object_getClass(object);
        let name = std::ffi::CStr::from_ptr(class_getName(class))
            .to_string_lossy()
            .into_owned();
        for &(sel, imp, k) in swaps {
            let m = class_getInstanceMethod(class, sel_registerName(sel.as_ptr()));
            if m.is_null() {
                eprintln!("victory-metal spy: {name} has no {sel:?}");
                continue;
            }
            ORIG[k].store(method_setImplementation(m, imp) as usize, Relaxed);
        }
        eprintln!("victory-metal spy: watching {name}");
    }
}

/// Also watches a Metal 4 queue's class and a legacy queue's class.
pub fn install_queues(queue4: Id, legacy_queue: Id) {
    // SAFETY: each replacement matches its selector and calls the original.
    unsafe {
        swap(
            queue4,
            &[
                (c"commit:count:", q4_commit as *const c_void, 3),
                (
                    c"commit:count:options:",
                    q4_commit_options as *const c_void,
                    4,
                ),
                (c"signalEvent:value:", q4_signal as *const c_void, 5),
                (c"waitForEvent:value:", q4_wait as *const c_void, 6),
            ],
        );
        swap(
            legacy_queue,
            &[
                (c"commandBuffer", legacy_buffer as *const c_void, 7),
                (
                    c"commandBufferWithUnretainedReferences",
                    legacy_buffer_unretained as *const c_void,
                    8,
                ),
            ],
        );
    }
}

extern "C" fn commit(this: Id, sel: Sel) {
    COMMITS.fetch_add(1, Relaxed);
    // SAFETY: the original implementation, saved before ours replaced it.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel)>(ORIG[0].load(Relaxed))(this, sel)
    }
}

fn note_event(event: Id) {
    EVENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(event as usize);
}

extern "C" fn signal(this: Id, sel: Sel, event: Id, value: u64) {
    SIGNALS.fetch_add(1, Relaxed);
    LAST_SIGNAL.store(value, Relaxed);
    note_event(event);
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, u64)>(ORIG[1].load(Relaxed))(
            this, sel, event, value,
        )
    }
}

extern "C" fn wait(this: Id, sel: Sel, event: Id, value: u64) {
    WAITS.fetch_add(1, Relaxed);
    note_event(event);
    // SAFETY: as in `commit`.
    unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, u64)>(ORIG[2].load(Relaxed))(
            this, sel, event, value,
        )
    }
}

/// Swaps in the counting methods on `command_buffer`'s class (every command
/// buffer of this device has it), and starts the reports.
pub fn install(command_buffer: Id) {
    // SAFETY: Objective-C runtime calls on a live object's class; each
    // replacement has the replaced method's signature and calls the original.
    unsafe {
        let class = object_getClass(command_buffer);
        let name = std::ffi::CStr::from_ptr(class_getName(class))
            .to_string_lossy()
            .into_owned();
        let swaps: [(&std::ffi::CStr, *const c_void); 3] = [
            (c"commit", commit as *const c_void),
            (c"encodeSignalEvent:value:", signal as *const c_void),
            (c"encodeWaitForEvent:value:", wait as *const c_void),
        ];
        for (k, (sel, imp)) in swaps.into_iter().enumerate() {
            let m = class_getInstanceMethod(class, sel_registerName(sel.as_ptr()));
            if m.is_null() {
                eprintln!("victory-metal spy: {name} has no {sel:?}");
                continue;
            }
            ORIG[k].store(method_setImplementation(m, imp) as usize, Relaxed);
        }
        eprintln!("victory-metal spy: watching {name}");
    }
    if !std::env::var("VICTORY_METAL_SPY").is_ok_and(|v| v == "1") {
        return;
    }
    let _ = std::thread::Builder::new().name("victory-metal-spy".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let events = EVENTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashSet::len);
            eprintln!(
                "victory-metal spy: legacy: {} command buffers made, {} committed, {} event signals, {} event waits; Metal 4 queues: {} commits of {} buffers, {} signals, {} waits; last value {}, {} distinct events",
                LEGACY_BUFFERS.load(Relaxed),
                COMMITS.load(Relaxed),
                SIGNALS.load(Relaxed),
                WAITS.load(Relaxed),
                Q4_COMMITS.load(Relaxed),
                Q4_BUFFERS.load(Relaxed),
                Q4_SIGNALS.load(Relaxed),
                Q4_WAITS.load(Relaxed),
                LAST_SIGNAL.load(Relaxed),
                events
            );
        }
    });
}

// ---------------------------------------------------------------------
// Texture creations (M3, hybrid path): which Metal calls D3DMetal makes its
// textures with, how often, and of what, so that our native draws can use
// them. `VICTORY_METAL_SPY=1` reports every 5 s.

use objc2::msg_send;
use objc2::runtime::AnyObject;

/// Per call: device `newTextureWithDescriptor:`, heap `newTextureWithDescriptor:offset:`,
/// heap `newTextureWithDescriptor:`, buffer `newTextureWithDescriptor:offset:bytesPerRow:`.
static TEXTURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TEXTURE_FIRST: AtomicU64 = AtomicU64::new(0);
static THREADS: Mutex<Option<std::collections::BTreeMap<u32, u64>>> = Mutex::new(None);

unsafe extern "C" {
    fn pthread_mach_thread_np(thread: usize) -> u32;
    fn pthread_self() -> usize;
}

/// Counts texture creation `k`, logging the first 40 with their descriptors.
fn texture_made(k: usize, descriptor: Id, texture: Id) {
    crate::identity::made(k, descriptor, texture);
    if !std::env::var("VICTORY_METAL_SPY").is_ok_and(|v| v == "1") {
        return;
    }
    TEXTURES[k].fetch_add(1, Relaxed);
    // SAFETY: the calling thread's own id.
    let tid = unsafe { pthread_mach_thread_np(pthread_self()) };
    *THREADS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .entry(tid)
        .or_insert(0) += 1;
    if TEXTURE_FIRST.fetch_add(1, Relaxed) < 40 && !descriptor.is_null() {
        // SAFETY: a live MTLTextureDescriptor passed to the call being observed.
        let (w, h, d, fmt, usage, mips, ty): (usize, usize, usize, usize, usize, usize, usize) = unsafe {
            let o = &*(descriptor as *const AnyObject);
            (
                msg_send![o, width],
                msg_send![o, height],
                msg_send![o, depth],
                msg_send![o, pixelFormat],
                msg_send![o, usage],
                msg_send![o, mipmapLevelCount],
                msg_send![o, textureType],
            )
        };
        eprintln!(
            "victory-metal spy: texture via {} on thread {tid}: {w}x{h}x{d} format {fmt} type {ty} mips {mips} usage {usage:#x}",
            ["device", "heap+offset", "heap", "buffer"][k]
        );
    }
}

extern "C" fn new_texture_device(this: Id, sel: Sel, descriptor: Id) -> Id {
    // SAFETY: the original implementation, saved before ours replaced it.
    let made = unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id) -> Id>(orig(9))(
            this, sel, descriptor,
        )
    };
    texture_made(0, descriptor, made);
    made
}
extern "C" fn new_texture_heap_offset(this: Id, sel: Sel, descriptor: Id, offset: usize) -> Id {
    // SAFETY: as above.
    let made = unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, usize) -> Id>(orig(10))(
            this, sel, descriptor, offset,
        )
    };
    texture_made(1, descriptor, made);
    made
}
extern "C" fn new_texture_heap(this: Id, sel: Sel, descriptor: Id) -> Id {
    // SAFETY: as above.
    let made = unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id) -> Id>(orig(11))(
            this, sel, descriptor,
        )
    };
    texture_made(2, descriptor, made);
    made
}
extern "C" fn new_texture_buffer(
    this: Id,
    sel: Sel,
    descriptor: Id,
    offset: usize,
    row: usize,
) -> Id {
    // SAFETY: as above.
    let made = unsafe {
        std::mem::transmute::<usize, extern "C" fn(Id, Sel, Id, usize, usize) -> Id>(orig(12))(
            this, sel, descriptor, offset, row,
        )
    };
    texture_made(3, descriptor, made);
    made
}

/// Swaps in the counting texture creations on `device`'s, `heap`'s and
/// `buffer`'s classes (live samples of each).
pub fn install_textures(device: Id, heap: Id, buffer: Id) {
    // SAFETY: each replacement matches its selector and calls the original.
    unsafe {
        swap(
            device,
            &[(
                c"newTextureWithDescriptor:",
                new_texture_device as *const c_void,
                9,
            )],
        );
        swap(
            heap,
            &[
                (
                    c"newTextureWithDescriptor:offset:",
                    new_texture_heap_offset as *const c_void,
                    10,
                ),
                (
                    c"newTextureWithDescriptor:",
                    new_texture_heap as *const c_void,
                    11,
                ),
            ],
        );
        swap(
            buffer,
            &[(
                c"newTextureWithDescriptor:offset:bytesPerRow:",
                new_texture_buffer as *const c_void,
                12,
            )],
        );
    }
    if !std::env::var("VICTORY_METAL_SPY").is_ok_and(|v| v == "1") {
        return;
    }
    let _ = std::thread::Builder::new().name("victory-metal-spy-tex".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        let t = |k: usize| TEXTURES[k].load(Relaxed);
        let threads = THREADS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
        eprintln!(
            "victory-metal spy: textures made: device {}, heap+offset {}, heap {}, buffer {}; by thread {:?}",
            t(0),
            t(1),
            t(2),
            t(3),
            threads
        );
    });
}
