//! The bridge's end-to-end test under Wine: `victory-metal-host` injected,
//! commands through the ring, title-style memory shared with the GPU.
//!   bridge_smoke.exe <bridge.metallib, Windows path>
//! Built and run by tools/metal/bridge/run.sh.

#[cfg(not(windows))]
fn main() {
    eprintln!("bridge_smoke runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Binding, Client, Record};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::*;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const T: Duration = Duration::from_secs(20);
    const CHECK: u32 = 1;
    const ADD: u32 = 2;
    const INDIRECT: u32 = 3;

    fn alloc(bytes: usize) -> *mut u32 {
        // SAFETY: plain allocation, checked.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u32;
        assert!(!p.is_null());
        p
    }
    fn words<'a>(p: *mut u32, n: usize) -> &'a mut [u32] {
        // SAFETY: callers pass committed memory of at least n words.
        unsafe { std::slice::from_raw_parts_mut(p, n) }
    }
    fn pattern(i: usize, seed: u32) -> u32 {
        (i as u32).wrapping_mul(2654435761) ^ seed
    }

    struct Run {
        c: Client,
        next_id: u32,
        failures: u32,
    }

    impl Run {
        fn buffer(&mut self, p: *mut u32, bytes: usize) -> u32 {
            self.next_id += 1;
            self.c
                .push(&Record::make_buffer(self.next_id, p as u64, bytes as u64));
            self.next_id
        }
        fn finish(&mut self) -> Result<f64, String> {
            let t = Instant::now();
            let f = self.c.commit();
            self.c.wait(f, T)?;
            Ok(t.elapsed().as_secs_f64() * 1e6)
        }
        fn add(&self, buf: u32, n: u32) {
            let groups = n.div_ceil(256);
            self.c.push(&Record::dispatch(
                ADD,
                [groups, 1, 1],
                [256, 1, 1],
                &[Binding {
                    buffer: buf,
                    index: 0,
                    offset: 0,
                }],
                2,
                &n.to_le_bytes(),
            ));
        }
        fn report(&mut self, name: &str, ok: bool, detail: String) {
            println!("{:<52} {} {detail}", name, if ok { "OK  " } else { "FAIL" });
            if !ok {
                self.failures += 1;
            }
        }

        /// CPU pattern -> GPU check + write -> CPU check, through `view` (another
        /// mapping of `mem`, or `mem` itself).
        fn coherent(
            &mut self,
            name: &str,
            mem: *mut u32,
            view: *mut u32,
            bytes: usize,
            bad: u32,
            badp: *mut u32,
        ) -> Result<(), String> {
            let n = bytes / 4;
            let id = self.buffer(mem, bytes);
            let mut detail = String::new();
            let mut ok = true;
            for round in 0..2u32 {
                let seed = 0x0123_4567 ^ round.wrapping_mul(0x9e37_79b9);
                words(view, n)
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, w)| *w = pattern(i, seed));
                words(badp, 1)[0] = 0;
                let mut p = [0u8; 8];
                p[..4].copy_from_slice(&seed.to_le_bytes());
                p[4..].copy_from_slice(&(n as u32).to_le_bytes());
                let binds = [
                    Binding {
                        buffer: id,
                        index: 0,
                        offset: 0,
                    },
                    Binding {
                        buffer: bad,
                        index: 1,
                        offset: 0,
                    },
                ];
                self.c.push(&Record::dispatch(
                    CHECK,
                    [(n as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &binds,
                    2,
                    &p,
                ));
                let us = self.finish()?;
                let stale = words(badp, 1)[0];
                let unwritten = words(view, n)
                    .iter()
                    .enumerate()
                    .filter(|&(i, &w)| w != pattern(i, seed).wrapping_mul(3).wrapping_add(1))
                    .count();
                ok &= stale == 0 && unwritten == 0;
                detail += &format!(
                    "[round {round}: {us:.0} us, GPU stale {stale}, CPU unwritten {unwritten}] "
                );
            }
            self.c.push(&Record::free_buffer(id));
            self.report(name, ok, detail);
            Ok(())
        }
    }

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nBRIDGE PASS");
                0
            }
            Ok(n) => {
                println!("\nBRIDGE FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nBRIDGE ERROR: {e}");
                2
            }
        }
    }

    fn run() -> Result<u32, String> {
        let lib_path = std::env::args()
            .nth(1)
            .ok_or("usage: bridge_smoke.exe <bridge.metallib>")?;
        let metallib = std::fs::read(&lib_path).map_err(|e| format!("{lib_path}: {e}"))?;
        let t = Instant::now();
        let c = Client::connect(Duration::from_secs(15))?;
        println!(
            "connected to {} after {:.0} ms\n",
            c.shared().device(),
            t.elapsed().as_secs_f64() * 1e3
        );
        let mut r = Run {
            c,
            next_id: 100,
            failures: 0,
        };
        r.c.push(&Record::make_library(1, &metallib));
        r.c.push(&Record::make_compute(CHECK, 1, "check"));
        r.c.push(&Record::make_compute(ADD, 1, "add1"));
        r.c.push(&Record::make_compute(INDIRECT, 1, "indirect_add"));
        r.finish()?;

        let badp = alloc(65536);
        let bad = r.buffer(badp, 65536);

        // 1. Coherence through the ring: private memory, a section view, and
        //    the CPU writing through a second view of the same section.
        let mb = 1usize << 20;
        let private = alloc(64 * mb);
        r.coherent(
            "private memory, 64 MiB",
            private,
            private,
            64 * mb,
            bad,
            badp,
        )?;
        let sec = 64 * mb;
        // SAFETY: plain Win32 calls, results checked.
        let (v1, v2) = unsafe {
            let s = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                sec as u32,
                std::ptr::null(),
            );
            let ph = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                2 * sec,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            );
            assert!(!s.is_null() && !ph.is_null());
            VirtualFree(ph, sec, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let v1 = MapViewOfFile3(
                s,
                GetCurrentProcess(),
                ph,
                0,
                sec,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            let v2 = MapViewOfFile3(
                s,
                GetCurrentProcess(),
                (ph as *mut u8).add(sec) as _,
                0,
                sec,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert!(!v1.Value.is_null() && !v2.Value.is_null());
            (v1.Value as *mut u32, v2.Value as *mut u32)
        };
        r.coherent(
            "section view (MapViewOfFile3), 64 MiB",
            v1,
            v1,
            sec,
            bad,
            badp,
        )?;
        r.coherent(
            "section view, CPU through the other view",
            v1,
            v2,
            sec,
            bad,
            badp,
        )?;

        // 2. Aliasing: several Metal buffers over the same pages, used one
        //    after the other in one command buffer. Metal tracks hazards per
        //    buffer object, not per page, so this shows whether aliased
        //    buffers need explicit ordering.
        let n = 8 * mb / 4;
        for (name, a, b) in [
            (
                "aliasing: two buffers over the same private pages",
                private,
                private,
            ),
            ("aliasing: buffers over two views of one section", v1, v2),
        ] {
            words(a, n).fill(0);
            let (ia, ib) = (r.buffer(a, n * 4), r.buffer(b, n * 4));
            for _ in 0..8 {
                r.add(ia, n as u32);
                r.add(ib, n as u32);
            }
            r.finish()?;
            let wrong = words(a, n).iter().filter(|&&w| w != 16).count();
            r.report(
                name,
                wrong == 0,
                format!("16 alternating +1 passes, {wrong} of {n} words not 16"),
            );
            r.c.push(&Record::free_buffer(ia));
            r.c.push(&Record::free_buffer(ib));
        }
        // Overlapping, not identical: [0, 8 MiB) and [4 MiB, 12 MiB). Without
        // barriers this is expected to race (reported, not failed); with a
        // barrier between passes it must be exact.
        for (mode, barriers) in [(0, false), (1, true), (2, false)] {
            words(private, 3 * n / 2).fill(0);
            let (ia, ib) = (
                r.buffer(private, n * 4),
                r.buffer(private.wrapping_add(n / 2), n * 4),
            );
            for _ in 0..8 {
                r.add(ia, n as u32);
                if barriers {
                    r.c.push(&Record::barrier());
                }
                if mode == 2 {
                    r.finish()?;
                }
                r.add(ib, n as u32);
                if barriers {
                    r.c.push(&Record::barrier());
                }
                if mode == 2 {
                    r.finish()?;
                }
            }
            r.finish()?;
            let w = words(private, 3 * n / 2);
            let wrong = w
                .iter()
                .enumerate()
                .filter(|&(i, &v)| v != if i < n / 2 || i >= n { 8 } else { 16 })
                .count();
            let mut hist = std::collections::BTreeMap::new();
            for (i, &v) in w.iter().enumerate() {
                let region = if i < n / 2 {
                    "A only"
                } else if i < n {
                    "shared"
                } else {
                    "B only"
                };
                *hist.entry((region, v)).or_insert(0usize) += 1;
            }
            println!("    values by region: {hist:?}");
            if mode == 2 {
                r.report(
                    "aliasing: overlapping buffers, commit+wait per pass",
                    wrong == 0,
                    format!("{wrong} words wrong"),
                );
                r.c.push(&Record::free_buffer(ia));
                r.c.push(&Record::free_buffer(ib));
                continue;
            }
            if barriers {
                println!(
                    "{:<52} INFO {wrong} words wrong (VICTORY_METAL_BARRIER)",
                    "aliasing: overlapping buffers, Barrier between passes"
                );
            } else {
                println!(
                    "{:<52} INFO {wrong} words wrong (expected: Metal tracks hazards per buffer object)",
                    "aliasing: overlapping buffers, no barriers"
                );
            }
            r.c.push(&Record::free_buffer(ia));
            r.c.push(&Record::free_buffer(ib));
        }

        // Title physical pages can be seen through several section views at
        // different offsets: views [0, 8 MiB) and [4 MiB, 12 MiB) of one section.
        // SAFETY: plain Win32 calls, results checked.
        let (w1, w2) = unsafe {
            let len = 8 * mb;
            let s = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                (12 * mb) as u32,
                std::ptr::null(),
            );
            let a = MapViewOfFile3(
                s,
                GetCurrentProcess(),
                std::ptr::null(),
                0,
                len,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            let b = MapViewOfFile3(
                s,
                GetCurrentProcess(),
                std::ptr::null(),
                (4 * mb) as u64,
                len,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert!(!a.Value.is_null() && !b.Value.is_null());
            (a.Value as *mut u32, b.Value as *mut u32)
        };
        for per_pass in [false, true] {
            words(w1, n).fill(0);
            words(w2, n).fill(0);
            let (ia, ib) = (r.buffer(w1, n * 4), r.buffer(w2, n * 4));
            for _ in 0..8 {
                r.add(ia, n as u32);
                if per_pass {
                    r.finish()?;
                }
                r.add(ib, n as u32);
                if per_pass {
                    r.finish()?;
                }
            }
            r.finish()?;
            // Through view 1: [0, 4 MiB) only A (8), [4, 8 MiB) both (16); view 2's upper half only B (8).
            let (a, b) = (words(w1, n), words(w2, n));
            let wrong = a
                .iter()
                .enumerate()
                .filter(|&(i, &v)| v != if i < n / 2 { 8 } else { 16 })
                .count()
                + b[n / 2..].iter().filter(|&&v| v != 8).count();
            if per_pass {
                r.report(
                    "aliasing: offset section views, commit+wait per pass",
                    wrong == 0,
                    format!("{wrong} words wrong"),
                );
            } else {
                println!(
                    "{:<52} INFO {wrong} words wrong",
                    "aliasing: offset section views, one command buffer"
                );
            }
            r.c.push(&Record::free_buffer(ia));
            r.c.push(&Record::free_buffer(ib));
        }

        // The design rule this leads to: one Metal buffer per title mapping,
        // ranges bound as offsets into it. The same overlap through one buffer
        // must be exact without any barrier (Metal tracks the one object).
        {
            words(private, 3 * n / 2).fill(0);
            let whole = r.buffer(private, 3 * n / 2 * 4);
            for _ in 0..8 {
                for offset in [0u64, (n / 2 * 4) as u64] {
                    let b = [Binding {
                        buffer: whole,
                        index: 0,
                        offset,
                    }];
                    r.c.push(&Record::dispatch(
                        ADD,
                        [(n as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &b,
                        2,
                        &(n as u32).to_le_bytes(),
                    ));
                }
            }
            r.finish()?;
            let w = words(private, 3 * n / 2);
            let wrong = w
                .iter()
                .enumerate()
                .filter(|&(i, &v)| v != if i < n / 2 || i >= n { 8 } else { 16 })
                .count();
            r.report(
                "aliasing: one buffer, overlapping offsets",
                wrong == 0,
                format!("{wrong} words wrong"),
            );
            r.c.push(&Record::free_buffer(whole));
        }

        // A canonical buffer over a whole large section (BRIDGE_BIG_GB=n): does
        // using it make all of it resident? Sleeps so the footprint can be read.
        if let Some(gb) = std::env::var("BRIDGE_BIG_GB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            let len = gb << 30;
            // SAFETY: plain Win32 calls, results checked.
            let big = unsafe {
                let s = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_COMMIT,
                    (len >> 32) as u32,
                    len as u32,
                    std::ptr::null(),
                );
                assert!(!s.is_null());
                let v = MapViewOfFile3(
                    s,
                    GetCurrentProcess(),
                    std::ptr::null(),
                    0,
                    len,
                    0,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert!(!v.Value.is_null());
                v.Value as *mut u32
            };
            println!("big section view of {gb} GiB at {big:p}; sleeping 6 s (before)");
            std::thread::sleep(Duration::from_secs(6));
            let t = Instant::now();
            let id = r.buffer(big, len);
            let made = r.finish()?;
            let words_ = 65536 / 4;
            for at in [0usize, len / 2, len - 65536] {
                let p = big.wrapping_add(at / 4);
                words(p, words_).fill(0);
                let b = [Binding {
                    buffer: id,
                    index: 0,
                    offset: at as u64,
                }];
                r.c.push(&Record::dispatch(
                    ADD,
                    [(words_ as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &b,
                    2,
                    &(words_ as u32).to_le_bytes(),
                ));
            }
            let used = r.finish()?;
            let ok = [0usize, len / 2, len - 65536].iter().all(|&at| {
                words(big.wrapping_add(at / 4), words_)
                    .iter()
                    .all(|&v| v == 1)
            });
            r.report(
                &format!("canonical {gb} GiB section buffer"),
                ok,
                format!(
                    "make {made:.0} us, first use {used:.0} us, total {:.1} ms",
                    t.elapsed().as_secs_f64() * 1e3
                ),
            );
            let mut later = Vec::new();
            for k in 0..5u64 {
                let b = [Binding {
                    buffer: id,
                    index: 0,
                    offset: (k << 28) % len as u64,
                }];
                r.c.push(&Record::dispatch(
                    ADD,
                    [(words_ as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &b,
                    2,
                    &(words_ as u32).to_le_bytes(),
                ));
                later.push(format!("{:.0}", r.finish()?));
            }
            println!("    later uses (us): {}", later.join(", "));
            println!("sleeping 6 s (after use)");
            std::thread::sleep(Duration::from_secs(6));
            r.c.push(&Record::free_buffer(id));
        }

        // Data reached only through a GPU address in an argument buffer (the
        // way MSC's heap entries work), made resident with Resident.
        {
            let words_n = 1usize << 20;
            let data = alloc(words_n * 4);
            words(data, words_n)
                .iter_mut()
                .enumerate()
                .for_each(|(i, w)| *w = i as u32);
            let args = alloc(65536);
            let reply = alloc(65536) as *mut u64;
            r.next_id += 1;
            let id = r.next_id;
            r.c.push(&Record::make_buffer_reply(
                id,
                data as u64,
                (words_n * 4) as u64,
                reply as u64,
            ));
            let args_id = r.buffer(args, 65536);
            r.finish()?;
            // SAFETY: the Mac side wrote the reply before the commit completed.
            let gpu = unsafe { reply.read_volatile() };
            // SAFETY: `args` has 64 KiB.
            unsafe {
                (args as *mut u64).write(gpu);
                args.add(2).write(words_n as u32);
            }
            r.c.push(&Record::resident(id, true));
            let b = [Binding {
                buffer: args_id,
                index: 0,
                offset: 0,
            }];
            r.c.push(&Record::dispatch(
                INDIRECT,
                [(words_n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                &b,
                0,
                &[],
            ));
            r.finish()?;
            let wrong = words(data, words_n)
                .iter()
                .enumerate()
                .filter(|&(i, &w)| w != i as u32 + 5)
                .count();
            r.report(
                "argument buffer with GPU address, Resident",
                gpu != 0 && wrong == 0,
                format!("gpu address {gpu:#x}, {wrong} words wrong"),
            );
            r.c.push(&Record::resident(id, false));
            r.c.push(&Record::free_buffer(id));
            r.c.push(&Record::free_buffer(args_id));
        }

        // Private title memory: a buffer over committed pages of a
        // reservation, which are then decommitted and committed again. Does the
        // GPU see the pages the CPU sees after each step? (A buffer over pages
        // only reserved is refused by newBufferWithBytesNoCopy: measured.)
        {
            let len = 16 * mb;
            // SAFETY: plain Win32 calls, results checked.
            let res = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) }
                as *mut u32;
            assert!(!res.is_null());
            // SAFETY: as above.
            assert!(!unsafe { VirtualAlloc(res as _, mb, MEM_COMMIT, PAGE_READWRITE) }.is_null());
            let id = r.buffer(res, mb);
            r.finish()?;
            let made = r.c.shared().error().is_none();
            let n = mb / 4;
            let mut steps = Vec::new();
            let mut id = id;
            for (step, what) in [
                "committed before the buffer",
                "decommitted and committed again",
                "the buffer made again",
            ]
            .iter()
            .enumerate()
            {
                // SAFETY: as above.
                unsafe {
                    if step == 1 {
                        VirtualFree(res as _, mb, MEM_DECOMMIT);
                        assert!(!VirtualAlloc(res as _, mb, MEM_COMMIT, PAGE_READWRITE).is_null());
                    }
                }
                if step == 2 {
                    r.c.push(&Record::free_buffer(id));
                    id = r.buffer(res, mb);
                }
                let seed = 0x55 + step as u32;
                words(res, n)
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, w)| *w = pattern(i, seed));
                words(badp, 1)[0] = 0;
                let mut p = [0u8; 8];
                p[..4].copy_from_slice(&seed.to_le_bytes());
                p[4..].copy_from_slice(&(n as u32).to_le_bytes());
                let binds = [
                    Binding {
                        buffer: id,
                        index: 0,
                        offset: 0,
                    },
                    Binding {
                        buffer: bad,
                        index: 1,
                        offset: 0,
                    },
                ];
                r.c.push(&Record::dispatch(
                    CHECK,
                    [(n as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &binds,
                    2,
                    &p,
                ));
                r.finish()?;
                let stale = words(badp, 1)[0];
                let unwritten = words(res, n)
                    .iter()
                    .enumerate()
                    .filter(|&(i, &w)| w != pattern(i, seed).wrapping_mul(3).wrapping_add(1))
                    .count();
                steps.push((what, stale, unwritten));
            }
            // Expected: the buffer keeps the old pages after a decommit (step 1
            // stale); a buffer made again sees the new ones.
            let ok =
                made && steps[0].1 == 0 && steps[0].2 == 0 && steps[2].1 == 0 && steps[2].2 == 0;
            println!(
                "{:<52} INFO after decommit+commit the old buffer sees stale pages: {} of {n} words",
                "private: decommit under a live buffer", steps[1].1
            );
            r.report(
                "private: buffer made again after decommit",
                ok,
                format!("made {made}; {steps:?}"),
            );
            r.c.push(&Record::free_buffer(id));
        }

        // 3. Costs.
        println!();
        let tiny = r.buffer(private, 65536);
        let t = Instant::now();
        for _ in 0..10_000 {
            r.c.push(&Record::dispatch(
                ADD,
                [1, 1, 1],
                [64, 1, 1],
                &[Binding {
                    buffer: tiny,
                    index: 0,
                    offset: 0,
                }],
                2,
                &64u32.to_le_bytes(),
            ));
        }
        let encode = t.elapsed().as_secs_f64() * 1e6;
        let gpu = r.finish()?;
        println!(
            "10,000 small dispatches: {:.2} us each to queue on the PE side, {:.1} ms more to completion",
            encode / 1e4,
            gpu / 1e3
        );
        let t = Instant::now();
        for _ in 0..1000 {
            r.add(tiny, 64);
            r.finish()?;
        }
        println!(
            "submit round trip (1 dispatch, commit, wait): {:.1} us",
            t.elapsed().as_secs_f64() * 1e3
        );
        let t = Instant::now();
        for _ in 0..1000 {
            r.finish()?;
        }
        println!(
            "empty commit round trip: {:.1} us",
            t.elapsed().as_secs_f64() * 1e3
        );
        let t = Instant::now();
        for i in 0..1000u32 {
            let id = r.buffer(private.wrapping_add(i as usize * 4096), 1 << 20);
            r.c.push(&Record::free_buffer(id));
        }
        r.finish()?;
        println!(
            "1,000 NoCopy buffers made and freed (1 MiB each, 16 KiB steps): {:.1} us each",
            t.elapsed().as_secs_f64() * 1e3
        );
        if let Some(e) = r.c.shared().error() {
            println!("Mac side reported: {e}");
            r.failures += 1;
        }
        Ok(r.failures)
    }
}
