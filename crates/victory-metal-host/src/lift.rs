//! Lifting Wine's write watch for a moment, to wrap title memory in a
//! NoCopy buffer (#35, #14). Wine emulates `MEM_WRITE_WATCH` with 4 KiB
//! read-only pages, and Metal refuses NoCopy over the 4 KiB-split map
//! entries they leave; it checks only at creation, so a buffer made while
//! the range is read-write keeps working after the watch is back (#14's
//! probe). The PE side asks for it only while it waits, inside the title's
//! allocation call (`private_committed`), before the range is handed out:
//! no title write can come in the window.
//!
//! Each entry's protection is read (`vm_region_submap_info_64.protection`,
//! word 0: word 2 was N26's mistake) and put back over exactly its range,
//! and the result is checked against the list read before.

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
    fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
}

const READ_WRITE: i32 = 3;

/// One map entry over part of a range: start, end, protection, maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub start: u64,
    pub end: u64,
    pub prot: i32,
    pub max: i32,
}

/// The map entries over `[addr, addr + len)`, cut to it; `None` if part of
/// it is unmapped.
pub fn entries(addr: u64, len: u64) -> Option<Vec<Entry>> {
    let end = addr.checked_add(len)?;
    let mut at = addr;
    let mut out = Vec::new();
    while at < end {
        let (mut a, mut size, mut depth) = (at, 0u64, 0u32);
        let mut info = [0i32; 24];
        let mut count = 19u32;
        // SAFETY: a documented Mach call on this task, with room for its info.
        let kr = unsafe {
            mach_vm_region_recurse(mach_task_self_, &mut a, &mut size, &mut depth, info.as_mut_ptr(), &mut count)
        };
        if kr != 0 || a > at {
            return None;
        }
        let e = Entry { start: at, end: a.saturating_add(size).min(end), prot: info[0], max: info[1] };
        // Neighbours with the same protections are one for our purposes.
        match out.last_mut() {
            Some(Entry { end, prot, max, .. }) if *end == e.start && *prot == e.prot && *max == e.max => *end = e.end,
            _ => out.push(e),
        }
        at = e.end;
    }
    Some(out)
}

/// What [`with_read_write`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Lifted {
    /// The range was read-write all through already.
    NotNeeded,
    /// Lifted and put back as it was.
    Restored,
    /// Not lifted: unmapped, or an entry's maximum has no read-write.
    Refused,
    /// Put back, but the entries differ from before (logged).
    Differs,
}

/// Whether `[addr, addr + len)` has pages without read and write that a
/// lift could open (mapped, maximum read-write).
pub fn needs_lift(addr: u64, len: u64) -> bool {
    entries(addr, len).is_some_and(|e| {
        e.iter().any(|e| e.prot & READ_WRITE != READ_WRITE) && e.iter().all(|e| e.max & READ_WRITE == READ_WRITE)
    })
}

/// Puts each entry's protection back when dropped.
struct Restore<'a>(&'a [Entry]);

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        for e in self.0 {
            // SAFETY: the entry's own range and protection, as read before.
            let failed = unsafe { mprotect(e.start as *mut _, (e.end - e.start) as usize, e.prot) } != 0;
            if failed {
                eprintln!("victory-metal: restoring protection {:#x} at {:#x}..{:#x} failed", e.prot, e.start, e.end);
            }
        }
    }
}

/// Runs `f` with `[addr, addr + len)` read-write, then puts each entry's
/// protection back. Only while nothing else can write the range.
pub fn with_read_write<T>(addr: u64, len: u64, f: impl FnOnce() -> T) -> (T, Lifted) {
    let Some(before) = entries(addr, len) else {
        return (f(), Lifted::Refused);
    };
    if before.iter().all(|e| e.prot & READ_WRITE == READ_WRITE) {
        return (f(), Lifted::NotNeeded);
    }
    if before.iter().any(|e| e.max & READ_WRITE != READ_WRITE) {
        return (f(), Lifted::Refused);
    }
    // SAFETY: a mapped range (checked above), its maximum allows it.
    if unsafe { mprotect(addr as *mut _, len as usize, READ_WRITE) } != 0 {
        return (f(), Lifted::Refused);
    }
    // Put back when `f` returns or panics: the title must never be left
    // with a range it expects write-watched open for writing.
    let restore = Restore(&before);
    let t = f();
    drop(restore);
    let after = entries(addr, len);
    if after.as_ref() == Some(&before) {
        (t, Lifted::Restored)
    } else {
        eprintln!("victory-metal: protections at {addr:#x} differ after lifting the watch: before {before:x?}, after {after:x?}");
        (t, Lifted::Differs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};
    use std::ptr::NonNull;

    unsafe extern "C" {
        fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
        fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    }
    const MAP_PRIVATE: i32 = 0x2;
    const MAP_ANON: i32 = 0x1000;
    const PROT_READ: i32 = 1;

    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    /// The system's page size: 4 KiB under Rosetta (the case this guards),
    /// 16 KiB on native arm64, where mprotect works in whole pages.
    fn page() -> usize {
        // SAFETY: a plain libc query.
        unsafe { getpagesize() as usize }
    }

    /// A watched region (read-only from the second 4 KiB page, a page of
    /// no access past the middle) is wrapped once lifted, and its entries
    /// come back as they were.
    #[test]
    fn a_watched_range_is_wrapped_and_its_protections_come_back() {
        const LEN: usize = 256 << 10;
        // SAFETY: a fresh anonymous mapping, unmapped at the end.
        let base = unsafe { mmap(std::ptr::null_mut(), LEN, READ_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        assert!(!base.is_null() && base as isize != -1);
        let at = base as u64;
        // SAFETY: inside the mapping.
        unsafe {
            mprotect((at + page() as u64) as *mut _, LEN - page(), PROT_READ);
            mprotect((at + 8 * page() as u64) as *mut _, page(), 0);
        }
        let before = entries(at, LEN as u64).unwrap();
        assert!(before.len() >= 3, "{before:x?}");
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let make = || {
            // SAFETY: a live mapping that outlives the buffer.
            unsafe {
                device.newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(base).unwrap(),
                    LEN,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
            }
        };
        let (buffer, lifted) = with_read_write(at, LEN as u64, make);
        assert_eq!(lifted, Lifted::Restored);
        assert!(buffer.is_some(), "NoCopy refused even with the range read-write");
        assert_eq!(entries(at, LEN as u64).unwrap(), before);
        drop(buffer);
        // SAFETY: the mapping made above.
        unsafe { munmap(base, LEN) };
    }

    /// Why the Mac side lifts before its first try: once Metal refused a
    /// range, it refuses it read-write too (seen under Rosetta).
    #[test]
    fn a_refusal_sticks_so_the_lift_comes_first() {
        const LEN: usize = 64 << 10;
        // SAFETY: a fresh anonymous mapping, unmapped at the end.
        let base = unsafe { mmap(std::ptr::null_mut(), LEN, READ_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        let at = base as u64;
        // SAFETY: inside the mapping.
        unsafe { mprotect((at + page() as u64) as *mut _, LEN - page(), PROT_READ) };
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        // SAFETY: a live mapping that outlives the buffers.
        let make = || unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(base).unwrap(),
                LEN,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
        if make().is_some() {
            // Native arm64 Metal takes read-only pages; the refusal is seen
            // under Rosetta (CrossOver), where this test has its point.
            eprintln!("not refused here: skipped");
            // SAFETY: the mapping made above.
            unsafe { munmap(base, LEN) };
            return;
        }
        let (again, _) = with_read_write(at, LEN as u64, make);
        eprintln!("after a refusal, lifted: {}", if again.is_some() { "made" } else { "refused" });
        drop(again);
        // SAFETY: the mapping made above.
        unsafe { munmap(base, LEN) };
    }

    #[test]
    fn a_read_write_range_needs_no_lift() {
        let v = vec![0u8; 1 << 16];
        let (_, lifted) = with_read_write(v.as_ptr() as u64, 4096, || ());
        assert_eq!(lifted, Lifted::NotNeeded);
    }
}
