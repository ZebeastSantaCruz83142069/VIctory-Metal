//! End-to-end test of `Cmd::CopyBuffers` under Wine: `victory-metal-host`
//! injected, title copies done by the GPU between NoCopy buffers over
//! private memory and a section view, checked from the CPU against the same
//! copies done by the CPU. No metallib.
//!   copy_buffers.exe
//! Built and run by tools/metal/writes/run.sh.

#[cfg(not(windows))]
fn main() {
    eprintln!("copy_buffers runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{BufferCopy, Client, Record, ValueWrite};
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nCOPIES PASS");
                0
            }
            Ok(n) => {
                println!("\nCOPIES FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nCOPIES ERROR: {e}");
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

    fn fill(p: *mut u8, seed: u32) {
        for (i, b) in bytes(p).iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(2654435761) ^ seed).to_le_bytes()[1];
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
        fn check(&mut self, name: &str, got: &[u8], want: &[u8], us: f64) {
            let wrong = got.iter().zip(want).filter(|(a, b)| a != b).count();
            let ok = wrong == 0 && got.len() == want.len();
            println!(
                "{} {name}: {wrong} of {} bytes wrong ({us:.0} µs commit and wait)",
                if ok { "ok  " } else { "FAIL" },
                want.len()
            );
            if !ok {
                self.failures += 1;
            }
        }
    }

    fn copy(
        src: u32,
        src_offset: usize,
        dst: u32,
        dst_offset: usize,
        len: usize,
        overlapping: bool,
    ) -> BufferCopy {
        BufferCopy {
            src,
            dst,
            src_offset: src_offset as u64,
            dst_offset: dst_offset as u64,
            len: len as u64,
            overlapping,
        }
    }

    fn run() -> Result<u32, String> {
        let c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}\n", c.shared().device());
        let mut r = Run {
            c,
            next_id: 0,
            failures: 0,
        };
        let (a, b) = (private(), section_view());
        let (ba, bb) = (r.buffer(a), r.buffer(b));

        // 1. Private memory into a section view.
        fill(a, 1);
        fill(b, 2);
        let mut want = bytes(b).to_vec();
        want[0x1000..0x1000 + 0x10000].copy_from_slice(&bytes(a)[0x40..0x40 + 0x10000]);
        r.c.push(&Record::copy_buffers(&[copy(
            ba, 0x40, bb, 0x1000, 0x10000, false,
        )]));
        let us = r.finish()?;
        r.check("private -> section view, 64 KiB", bytes(b), &want, us);

        // 2. and 3. Overlapping moves within one buffer, both directions.
        for (name, from, to) in [
            ("overlapping move forward (+16)", 0usize, 16usize),
            ("overlapping move backward (-16)", 16, 0),
        ] {
            fill(a, 3);
            let mut want = bytes(a).to_vec();
            let len = LEN - 64;
            want.copy_within(from..from + len, to);
            r.c.push(&Record::copy_buffers(&[copy(ba, from, ba, to, len, true)]));
            let us = r.finish()?;
            r.check(name, bytes(a), &want, us);
        }

        // 4. A copy reads what value writes before it stored, and a second
        //    copy in the same record reads what the first copied (order).
        fill(a, 4);
        fill(b, 5);
        r.c.push(&Record::write_values(&[ValueWrite {
            buffer: ba,
            bytes: 8,
            offset: 0x200,
            value: 0x1122_3344_5566_7788,
        }]));
        r.c.push(&Record::copy_buffers(&[
            copy(ba, 0x200, bb, 0x300, 8, false),
            copy(bb, 0x300, bb, 0x400, 8, false),
        ]));
        let us = r.finish()?;
        let v = 0x1122_3344_5566_7788u64.to_le_bytes();
        let got = [&bytes(b)[0x300..0x308], &bytes(b)[0x400..0x408]].concat();
        r.check(
            "value write, then two chained copies",
            &got,
            &[v, v].concat(),
            us,
        );

        // 5. Unaligned copies (the byte-copy kernel): odd offsets and length.
        fill(a, 8);
        fill(b, 9);
        let mut want = bytes(b).to_vec();
        want[0x1005..0x1005 + 1001].copy_from_slice(&bytes(a)[3..3 + 1001]);
        r.c.push(&Record::copy_buffers(&[copy(
            ba, 3, bb, 0x1005, 1001, false,
        )]));
        let us = r.finish()?;
        r.check(
            "unaligned copy (+3 -> +0x1005, 1001 bytes)",
            bytes(b),
            &want,
            us,
        );
        for (name, from, to) in [
            ("unaligned overlapping move forward (+3)", 1usize, 4usize),
            ("unaligned overlapping move backward (-3)", 4, 1),
        ] {
            fill(a, 10);
            let mut want = bytes(a).to_vec();
            let len = LEN - 61;
            want.copy_within(from..from + len, to);
            r.c.push(&Record::copy_buffers(&[copy(ba, from, ba, to, len, true)]));
            let us = r.finish()?;
            r.check(name, bytes(a), &want, us);
        }

        // 6. Blit, kernel and blit again in one record, each reading what
        //    the one before wrote: the encoders keep the list's order.
        fill(a, 11);
        fill(b, 12);
        let mut want = bytes(b).to_vec();
        want[0x100..0x108].copy_from_slice(&bytes(a)[0..8]);
        let mid: Vec<u8> = want[0x101..0x106].to_vec();
        want[0x203..0x208].copy_from_slice(&mid);
        let last: Vec<u8> = want[0x200..0x208].to_vec();
        want[0x300..0x308].copy_from_slice(&last);
        r.c.push(&Record::copy_buffers(&[
            copy(ba, 0, bb, 0x100, 8, false),
            copy(bb, 0x101, bb, 0x203, 5, false),
            copy(bb, 0x200, bb, 0x300, 8, false),
        ]));
        let us = r.finish()?;
        r.check("blit, kernel, blit in order", bytes(b), &want, us);

        // 7. Cost: many small copies in one record.
        for n in [1usize, 64, 1024] {
            fill(a, 6);
            fill(b, 7);
            let copies: Vec<BufferCopy> = (0..n)
                .map(|i| copy(ba, 1024 * i, bb, 1024 * i, 1024, false))
                .collect();
            r.c.push(&Record::copy_buffers(&copies));
            let us = r.finish()?;
            let end = 1024 * n;
            let want = bytes(a)[..end].to_vec();
            r.check(
                &format!("{n} copies of 1 KiB ({:.2} µs a copy)", us / n as f64),
                &bytes(b)[..end],
                &want,
                us,
            );
        }
        if let Some(e) = r.c.shared().error() {
            println!("FAIL bridge error: {e}");
            r.failures += 1;
        }
        Ok(r.failures)
    }
}
