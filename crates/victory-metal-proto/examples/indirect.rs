//! End-to-end test of `Cmd::ClampIndirect` and `Cmd::DispatchIndirect`
//! under Wine: `victory-metal-host` injected, the title's dispatch records
//! in private memory (NoCopy), clamped on the GPU and dispatched from, with
//! a counting kernel compiled from source (`Cmd::MakeLibrarySource`). No
//! metallib.
//!   indirect.exe
//! Built and run by tools/metal/writes/run.sh.

#[cfg(not(windows))]
fn main() {
    eprintln!("indirect runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Binding, Client, IndirectCall, Record};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;
    const ARGS: usize = 0;
    const DEST: usize = 0x40000;
    const COUNT: usize = 0x80000;
    const HITS: usize = 0x90000;

    /// A group's threads each add one to `hits[0]`; `victory_test_write`
    /// stores a dispatch record of 3 groups (as a title pass writes its
    /// arguments).
    const KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void victory_test_count(device atomic_uint *hits [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    atomic_fetch_add_explicit(hits, 1, memory_order_relaxed);
}
kernel void victory_test_write(device uint *record [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) { record[0] = 3; record[1] = 1; record[2] = 1; }
}
"#;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nINDIRECT PASS");
                0
            }
            Ok(n) => {
                println!("\nINDIRECT FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nINDIRECT ERROR: {e}");
                2
            }
        }
    }

    struct Run {
        c: Client,
        mem: *mut u8,
        buffer: u32,
        failures: u32,
    }

    impl Run {
        fn words(&self, at: usize, n: usize) -> &mut [u32] {
            // SAFETY: inside the committed `LEN` bytes, 4-byte aligned.
            unsafe { std::slice::from_raw_parts_mut(self.mem.add(at) as *mut u32, n) }
        }
        fn at(&self, offset: usize, index: u32) -> Binding {
            Binding {
                buffer: self.buffer,
                index,
                offset: offset as u64,
            }
        }
        /// Clamps `records` dispatch records at ARGS into DEST (with the
        /// count at COUNT if `counted`), dispatches each from DEST, and
        /// gives the threads that ran and the time to commit and wait.
        fn dispatch(&mut self, records: u32, counted: bool) -> Result<(u32, f64), String> {
            self.words(HITS, 1)[0] = 0;
            let count = counted.then(|| self.at(COUNT, 0));
            let t = Instant::now();
            self.c.push(&Record::clamp_indirect(
                2,
                12,
                records,
                1 << 20,
                self.at(ARGS, 0),
                count,
                self.at(DEST, 0),
            ));
            for k in 0..records as usize {
                self.c.push(&Record::dispatch_indirect(
                    1,
                    [64, 1, 1],
                    self.at(DEST + 12 * k, 0),
                    &[self.at(HITS, 0)],
                    0,
                    &[],
                ));
            }
            let f = self.c.commit();
            self.c.wait(f, T)?;
            Ok((self.words(HITS, 1)[0], t.elapsed().as_secs_f64() * 1e6))
        }
        fn check(&mut self, name: &str, got: u32, want: u32, us: f64) {
            let ok = got == want;
            println!(
                "{} {name}: {got} threads ran, {want} expected ({us:.0} µs commit and wait)",
                if ok { "ok  " } else { "FAIL" }
            );
            if !ok {
                self.failures += 1;
            }
        }
    }

    fn run() -> Result<u32, String> {
        let c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}\n", c.shared().device());
        // SAFETY: plain allocation, checked.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        if mem.is_null() {
            return Err("no memory".into());
        }
        let mut r = Run {
            c,
            mem,
            buffer: 1,
            failures: 0,
        };
        r.c.push(&Record::make_buffer(1, mem as u64, LEN as u64));
        r.c.push(&Record::make_library_source(1, KERNELS));
        r.c.push(&Record::make_compute(1, 1, "victory_test_count"));
        r.c.push(&Record::make_compute(2, 1, "victory_test_write"));

        // 1. A record the CPU wrote: 4x2 groups of 64.
        r.words(ARGS, 3).copy_from_slice(&[4, 2, 1]);
        let (got, us) = r.dispatch(1, false)?;
        r.check("dispatch of 4x2 groups", got, 512, us);

        // 2. A record a kernel wrote just before, in the same command buffer.
        r.words(ARGS, 3).copy_from_slice(&[0, 0, 0]);
        r.words(HITS, 1)[0] = 0;
        r.c.push(&Record::dispatch(2, [1, 1, 1], [1, 1, 1], &[r.at(ARGS, 0)], 0, &[]));
        r.c.push(&Record::barrier());
        let (got, us) = r.dispatch(1, false)?;
        r.check("record written by a kernel before", got, 192, us);

        // 3. Garbage: past 2^20 groups in all, it runs none.
        r.words(ARGS, 3).copy_from_slice(&[u32::MAX, u32::MAX, 1]);
        let (got, us) = r.dispatch(1, false)?;
        r.check("garbage record clamped", got, 0, us);

        // 4. Four records, a count of 2: only two run.
        for k in 0..4 {
            r.words(ARGS + 12 * k, 3).copy_from_slice(&[1, 1, 1]);
        }
        r.words(COUNT, 1)[0] = 2;
        let (got, us) = r.dispatch(4, true)?;
        r.check("4 records under a count of 2", got, 128, us);

        // 5. A count above the records: all of them.
        r.words(COUNT, 1)[0] = 1000;
        let (got, us) = r.dispatch(4, true)?;
        r.check("4 records under a count of 1000", got, 256, us);

        // 6. Cost: 1024 records, one group each.
        for k in 0..1024 {
            r.words(ARGS + 12 * k, 3).copy_from_slice(&[1, 1, 1]);
        }
        let (got, us) = r.dispatch(1024, false)?;
        r.check(
            &format!("1024 records ({:.2} µs a record)", us / 1024.0),
            got,
            1024 * 64,
            us,
        );

        // 7. As the game calls it: one record per call, each clamped on its
        //    own before its dispatch (2.6M calls in 7 minutes, all of one).
        r.words(HITS, 1)[0] = 0;
        let t = Instant::now();
        for k in 0..1024usize {
            let (args, dest) = (r.at(ARGS + 12 * k, 0), r.at(DEST + 12 * k, 0));
            r.c.push(&Record::clamp_indirect(2, 12, 1, 1 << 20, args, None, dest));
            r.c.push(&Record::dispatch_indirect(1, [64, 1, 1], dest, &[r.at(HITS, 0)], 0, &[]));
        }
        let f = r.c.commit();
        r.c.wait(f, T)?;
        let us = t.elapsed().as_secs_f64() * 1e6;
        let got = r.words(HITS, 1)[0];
        r.check(&format!("1024 calls of one record ({:.2} µs a call)", us / 1024.0), got, 1024 * 64, us);

        // 8. The same calls clamped as one run (`Cmd::ClampIndirectRun`),
        //    with a garbage record among them.
        r.words(ARGS + 12 * 7, 3).copy_from_slice(&[u32::MAX, u32::MAX, 1]);
        r.words(DEST, 3 * 1024).fill(0xdead);
        r.words(HITS, 1)[0] = 0;
        let t = Instant::now();
        let calls: Vec<IndirectCall> = (0..1024usize)
            .map(|k| IndirectCall { kind: 2, args: r.at(ARGS + 12 * k, 0), dest: r.at(DEST + 12 * k, 0) })
            .collect();
        r.c.push(&Record::clamp_indirect_run(1 << 20, &calls));
        for c in &calls {
            r.c.push(&Record::dispatch_indirect(1, [64, 1, 1], c.dest, &[r.at(HITS, 0)], 0, &[]));
        }
        let f = r.c.commit();
        r.c.wait(f, T)?;
        let us = t.elapsed().as_secs_f64() * 1e6;
        let got = r.words(HITS, 1)[0];
        r.check(&format!("1024 calls as one run, one garbage ({:.2} µs a call)", us / 1024.0), got, 1023 * 64, us);
        Ok(r.failures)
    }
}
