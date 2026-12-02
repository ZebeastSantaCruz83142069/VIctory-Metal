//! The PE side: allocates the shared memory, tells the Mac side where it is,
//! and writes commands.

use super::{BOX_ENV, MAGIC, RING_BYTES, RING_OFFSET, Record, Shared};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
use windows_sys::Win32::System::Threading::{Sleep, SwitchToThread};

/// A connection to `victory-metal-host`.
pub struct Client {
    shared: Shared,
    fence: u64,
}

impl Client {
    /// Connects when [`BOX_ENV`] names a file (a Unix path) and the Mac
    /// side answers within `timeout`.
    pub fn connect(timeout: Duration) -> Result<Client, String> {
        let unix = std::env::var(BOX_ENV).map_err(|_| format!("{BOX_ENV} is not set"))?;
        let bytes = RING_OFFSET + RING_BYTES;
        // SAFETY: a plain allocation; checked for null below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        if base.is_null() {
            return Err("VirtualAlloc failed for the metal ring".into());
        }
        // SAFETY: fresh, zeroed, committed memory of `bytes`, kept for the process's life.
        let shared = unsafe { Shared::init(base, RING_BYTES) };
        let windows = format!("Z:{}", unix.replace('/', "\\"));
        std::fs::write(&windows, format!("{:x} {MAGIC:x}\n", base as usize))
            .map_err(|e| format!("cannot write {windows}: {e}"))?;
        let start = Instant::now();
        while shared.header().alive.load(Ordering::Acquire) == 0 {
            if start.elapsed() > timeout {
                return Err(format!(
                    "no answer from victory-metal-host after {timeout:?} (is it injected?)"
                ));
            }
            // SAFETY: plain call.
            unsafe { Sleep(1) };
        }
        Ok(Client { shared, fence: 0 })
    }

    pub fn shared(&self) -> &Shared {
        &self.shared
    }

    /// Queues one command.
    pub fn push(&self, rec: &Record) {
        self.shared.push(rec, || {
            // SAFETY: plain call.
            unsafe { SwitchToThread() };
        });
    }

    /// Queues one command if the ring has room now; false otherwise. For
    /// work that may be left out rather than make the caller wait (the native
    /// copies of pipelines, made while the title loads).
    pub fn try_push(&self, rec: &Record) -> bool {
        self.shared.try_push(rec)
    }

    /// Ends the work queued so far; returns its fence.
    pub fn commit(&mut self) -> u64 {
        self.fence += 1;
        self.push(&Record::commit(self.fence));
        self.fence
    }

    /// Commits the work so far, makes D3DMetal's queue wait for it before
    /// its next commit, and waits until that wait is queued (DECISIONS D10).
    /// False when the Mac side knows no D3DMetal queue (nothing ordered).
    pub fn commit_before_d3d(&mut self, timeout: Duration) -> Result<bool, String> {
        self.fence += 1;
        // Boxed: on a timeout it is leaked, as the Mac side may still answer.
        let answer = Box::new(0u64);
        let at = &*answer as *const u64 as u64;
        self.push(&Record::before_d3d(self.fence, at));
        let start = Instant::now();
        loop {
            // SAFETY: the Mac side writes the answer once.
            match unsafe { std::ptr::read_volatile(&*answer) } {
                0 => {}
                1 => return Ok(true),
                _ => return Ok(false),
            }
            if let Some(e) = self.shared.error() {
                return Err(e);
            }
            if start.elapsed() > timeout {
                Box::leak(answer);
                return Err("no answer to BeforeD3D".into());
            }
            std::hint::spin_loop();
        }
    }

    pub fn completed(&self) -> u64 {
        self.shared.header().completed.load(Ordering::Acquire)
    }

    /// Waits until the GPU finished `fence` (spinning first, then yielding).
    /// Gives up, with the Mac side's error if any, after `timeout`.
    pub fn wait(&self, fence: u64, timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        let mut spins = 0u32;
        // Only a failure that comes while waiting ends the wait: an earlier
        // one (a buffer Metal refused) is no reason for a wait on other work.
        let errors = self.shared.header().errors.load(Ordering::Acquire);
        while self.completed() < fence {
            if self.shared.header().errors.load(Ordering::Acquire) != errors
                && let Some(e) = self.shared.error()
            {
                return Err(e);
            }
            spins += 1;
            if spins < 4000 {
                std::hint::spin_loop();
            } else if start.elapsed() > timeout {
                return Err(format!(
                    "fence {fence} not reached after {timeout:?} (completed {})",
                    self.completed()
                ));
            } else {
                // SAFETY: plain call.
                unsafe { SwitchToThread() };
            }
        }
        Ok(())
    }
}
