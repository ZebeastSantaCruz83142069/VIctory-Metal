//! End-to-end test of `Cmd::WriteValues` under Wine: `victory-metal-host`
//! injected, bottom-of-pipe value writes stored by the GPU into title-style
//! memory (private and a section view), checked from the CPU. No metallib.
//!   write_values.exe
//! Built and run by tools/metal/writes/run.sh.

#[cfg(not(windows))]
fn main() {
    eprintln!("write_values runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Client, Record, ValueWrite};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nWRITES PASS");
                0
            }
            Ok(n) => {
                println!("\nWRITES FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nWRITES ERROR: {e}");
                2
            }
        }
    }

    fn private() -> *mut u8 {
        // SAFETY: plain allocation, checked.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!p.is_null());
        p
    }

    /// A view of a section, as the title's physical pages are.
    fn section_view() -> *mut u8 {
        // SAFETY: plain Win32 calls, results checked.
        unsafe {
            let s = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                LEN as u32,
                std::ptr::null(),
            );
            assert!(!s.is_null());
            let v = MapViewOfFile(s, FILE_MAP_ALL_ACCESS, 0, 0, LEN);
            assert!(!v.Value.is_null());
            v.Value as *mut u8
        }
    }

    fn bytes<'a>(p: *mut u8) -> &'a mut [u8] {
        // SAFETY: callers pass memory of `LEN` committed bytes.
        unsafe { std::slice::from_raw_parts_mut(p, LEN) }
    }

    fn fill(p: *mut u8) {
        for (i, b) in bytes(p).iter_mut().enumerate() {
            *b = (i as u32).wrapping_mul(2654435761).to_le_bytes()[0];
        }
    }

    struct Run {
        c: Client,
        next_id: u32,
        failures: u32,
    }

    impl Run {
        fn buffer(&mut self, p: *mut u8) -> u32 {
            self.next_id += 1;
            self.c
                .push(&Record::make_buffer(self.next_id, p as u64, LEN as u64));
            self.next_id
        }
        fn finish(&mut self) -> Result<f64, String> {
            let t = Instant::now();
            let f = self.c.commit();
            self.c.wait(f, T)?;
            Ok(t.elapsed().as_secs_f64() * 1e6)
        }
        fn check(&mut self, name: &str, ok: bool) {
            println!("{} {name}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                self.failures += 1;
            }
        }

        /// Writes of both widths land, a later write to the same bytes wins,
        /// and the bytes around them stay as they were.
        fn values(&mut self, name: &str, p: *mut u8) -> Result<(), String> {
            fill(p);
            let before = bytes(p).to_vec();
            let buf = self.buffer(p);
            let w = |offset: u64, bytes: u32, value: u64| ValueWrite {
                buffer: buf,
                bytes,
                offset,
                value,
            };
            let first = [
                w(0x10, 4, 0x1122_3344_dead_beef),
                w(0x18, 8, 0x0102_0304_0506_0708),
                w(0x100, 4, 1),
                w(LEN as u64 - 8, 8, u64::MAX),
            ];
            self.c.push(&Record::write_values(&first));
            // A second record in the same command buffer: after the first.
            self.c
                .push(&Record::write_values(&[w(0x100, 4, 2), w(0x104, 4, 3)]));
            let us = self.finish()?;
            let mut want = before.clone();
            want[0x10..0x14].copy_from_slice(&0xdead_beefu32.to_le_bytes());
            want[0x18..0x20].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
            want[0x100..0x104].copy_from_slice(&2u32.to_le_bytes());
            want[0x104..0x108].copy_from_slice(&3u32.to_le_bytes());
            want[LEN - 8..].copy_from_slice(&u64::MAX.to_le_bytes());
            let got = bytes(p);
            let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            self.check(
                &format!("{name}: 6 writes in 2 records, {wrong} of {LEN} bytes wrong ({us:.0} µs commit and wait)"),
                wrong == 0,
            );
            Ok(())
        }

        /// The cost of many writes in one record.
        fn many(&mut self, p: *mut u8, n: usize) -> Result<(), String> {
            let buf = self.buffer(p);
            let writes: Vec<ValueWrite> = (0..n)
                .map(|i| ValueWrite {
                    buffer: buf,
                    bytes: 4,
                    offset: 4 * i as u64,
                    value: i as u64 ^ 0x5a5a,
                })
                .collect();
            self.c.push(&Record::write_values(&writes));
            let us = self.finish()?;
            let got = bytes(p);
            let wrong = (0..n)
                .filter(|&i| got[4 * i..4 * i + 4] != ((i as u32) ^ 0x5a5a).to_le_bytes())
                .count();
            self.check(
                &format!("{n} writes in one record: {wrong} wrong, {us:.0} µs commit and wait ({:.2} µs a write)", us / n as f64),
                wrong == 0,
            );
            Ok(())
        }
    }

    fn run() -> Result<u32, String> {
        let t = Instant::now();
        let c = Client::connect(Duration::from_secs(15))?;
        println!(
            "connected to {} after {:.0} ms\n",
            c.shared().device(),
            t.elapsed().as_secs_f64() * 1e3
        );
        let mut r = Run {
            c,
            next_id: 0,
            failures: 0,
        };
        // An empty command buffer first, for the baseline cost.
        let base = r.finish()?;
        println!("empty commit and wait: {base:.0} µs");
        r.values("private memory (VirtualAlloc)", private())?;
        r.values("section view (MapViewOfFile)", section_view())?;
        let p = private();
        for n in [1, 64, 4096] {
            r.many(p, n)?;
        }
        if let Some(e) = r.c.shared().error() {
            r.check(&format!("no bridge error ({e})"), false);
        }
        Ok(r.failures)
    }
}
