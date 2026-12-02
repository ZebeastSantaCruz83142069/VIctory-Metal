//! End-to-end test of a native list (#35, step 3) under Wine: our
//! emitter's smoke DXIL converted by Metal Shader Converter on the Mac side
//! (`Cmd::MakeComputeDxil`, threadgroup size from its reflection), then a
//! list encoded by `victory_metal_proto::native::records` (what the game
//! encodes) and run natively over title memory (NoCopy): a dispatch, a
//! barrier, then two indirect dispatches of the title's records clamped on
//! the GPU (one of 1 group reading what the first wrote, one of 0 groups
//! that must write nothing), then a copy of the first's output and a
//! bottom-of-pipe value write.
//!   native_list.exe <smoke.dxil>   (a Windows path)
//! Built and run by tools/metal/writes/run.sh (`native_list`), after
//! tools/metal/msc-smoke's Mac-side tool made smoke.dxil.
//!
//! The program reads the raw SRV at table +1 and writes out[i] = 3 * in[i] + i
//! through the raw UAV at table +2; the table is user data 0.

#[cfg(not(windows))]
fn main() {
    eprintln!("native_list runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::native::{Env, Heaps, ListOp, Scratch, records};
    use victory_metal_proto::{BufferCopy, Client, Record, RootParam, ValueWrite};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const MARK_NONE: u32 = u32::MAX;
    /// `victory_shader::emit::VIEW_WRITES_BYTES`.
    const VIEW_WRITES_BYTES: usize = (1 << 22 | 1 << 21) / 8 + 4 * (1 << 16) + 4;
    // The region's layout (byte offsets). The smoke shader's top-level
    // buffer (its reflection): user data at 0, view marks at 16, view
    // writes at 24; 32 bytes.
    const HEAP: usize = 0;
    const SLOTS: usize = 16;
    const SAMPLERS: usize = 0x1000;
    const TOP_LEVEL: [usize; 3] = [0x2000, 0x2100, 0x2200];
    const TOP_LEVEL_BYTES: usize = 32;
    const MARKS: usize = 0x3000;
    const INPUT: usize = 0x1_0000;
    const OUT: [usize; 3] = [0x2_0000, 0x3_0000, 0x4_0000];
    /// The title's indirect dispatch records, and the clamped copies.
    const RECORDS: usize = 0x5_0000;
    const SCRATCH: usize = 0x5_1000;
    /// Where the copy and the value write land.
    const COPIED: usize = 0x6_0000;
    const WRITTEN: usize = 0x6_1000;
    const BITMAP: usize = 0x10_0000;
    const REGION: usize = 4 << 20;
    const N: usize = 64;
    const BUF: u32 = 10;
    const PIPELINE: u32 = 1;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nNATIVE LIST PASS");
                0
            }
            Ok(n) => {
                println!("\nNATIVE LIST FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nNATIVE LIST ERROR: {e}");
                2
            }
        }
    }

    fn run() -> Result<u32, String> {
        let path = std::env::args().nth(1).ok_or("usage: native_list.exe <smoke.dxil>")?;
        let dxil = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        let mut c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}", c.shared().device());

        // The smoke shader's root signature (as msc_smoke's DXIL path).
        const VOLATILE: u32 = 2;
        let params = [
            RootParam { kind: RootParam::CONSTANTS, register: 0, space: 0, value: 4, visibility: 0 },
            RootParam { kind: RootParam::SRV, register: 2, space: 2, value: VOLATILE, visibility: 0 },
            RootParam { kind: RootParam::UAV, register: 1, space: 2, value: VOLATILE, visibility: 0 },
        ];
        let answer = Box::new(0u64);
        let t = Instant::now();
        c.push(&Record::make_compute_dxil(PIPELINE, 0xc00, &params, &[], &dxil, &*answer as *const u64 as u64));
        // The Mac side converts off its queue thread: the answer comes
        // after some commit.
        let mut got = 0;
        while got == 0 && t.elapsed() < T {
            let f = c.commit();
            c.wait(f, T)?;
            // SAFETY: the Mac side writes the answer once.
            got = unsafe { std::ptr::read_volatile(&*answer) };
            if got == 0 {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        println!("pipeline from DXIL ({} bytes): answer {got}, {:.1} ms", dxil.len(), t.elapsed().as_secs_f64() * 1e3);
        if got != 1 {
            return Err(format!("pipeline not made (answer {got}): {:?}", c.shared().error()));
        }

        // SAFETY: plain allocation, checked.
        let base = unsafe { VirtualAlloc(std::ptr::null(), REGION, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
        if base.is_null() {
            return Err("VirtualAlloc".into());
        }
        let reply = Box::new(0u64);
        c.push(&Record::make_buffer_reply(BUF, base as u64, REGION as u64, &*reply as *const u64 as u64));
        c.push(&Record::resident(BUF, true));
        let f = c.commit();
        c.wait(f, T)?;
        // SAFETY: written by the Mac side before the commit completed.
        let gpu = unsafe { (&*reply as *const u64).read_volatile() };
        if gpu == 0 {
            return Err("no buffer".into());
        }

        // SAFETY: every offset below lies in the committed region; the GPU
        // touches it only between the push and the wait.
        let u32s = |off: usize, n: usize| unsafe { std::slice::from_raw_parts_mut(base.add(off) as *mut u32, n) };
        // SAFETY: as above.
        let u64s = |off: usize, n: usize| unsafe { std::slice::from_raw_parts_mut(base.add(off) as *mut u64, n) };

        // Dispatch 0 (table 0): reads slot 1 (input), writes slot 2 (out 0).
        // Indirect 1 (table 64, 1 group): reads slot 3 (out 0), writes slot 4
        // (out 1). Indirect 2 (table 96, 0 groups): would read slot 4 and
        // write slot 5 (out 2).
        u32s(INPUT, N).iter_mut().enumerate().for_each(|(i, w)| *w = 7 + 1000 * i as u32);
        for o in OUT {
            u32s(o, 2 * N).fill(0xDEAD_BEEF);
        }
        let heap = u64s(HEAP, 3 * SLOTS);
        heap.fill(0);
        for (slot, off) in [(1, INPUT), (2, OUT[0]), (3, OUT[0]), (4, OUT[1]), (5, OUT[2])] {
            heap[3 * slot] = gpu + off as u64;
            heap[3 * slot + 2] = (4 * N) as u64;
        }
        let marks = u32s(MARKS, 2 * SLOTS);
        marks.fill(MARK_NONE);
        for uav in [2, 4, 5] {
            marks[2 * uav] = 5;
            marks[2 * uav + 1] = 0x100;
        }
        u32s(BITMAP, VIEW_WRITES_BYTES / 4).fill(0);
        let mut ops = Vec::new();
        u32s(RECORDS, 8).copy_from_slice(&[1, 1, 1, 0, 0, 1, 1, 0]);
        u32s(SCRATCH, 8).fill(0xDEAD_BEEF);
        for (i, table) in [0u32, 64, 96].into_iter().enumerate() {
            let at = TOP_LEVEL[i];
            u32s(at, TOP_LEVEL_BYTES / 4).fill(0);
            u32s(at, 1)[0] = table;
            u64s(at + 16, 1)[0] = gpu + MARKS as u64;
            u64s(at + 24, 1)[0] = gpu + BITMAP as u64;
            if i == 1 {
                ops.push(ListOp::Barrier);
            }
            let args = gpu + at as u64;
            ops.push(match i {
                0 => ListOp::Dispatch { pipeline: PIPELINE, groups: [1, 1, 1], args, textures: Vec::new() },
                _ => ListOp::DispatchIndirect { pipeline: PIPELINE, record: (RECORDS + 16 * (i - 1)) as u64, args, textures: Vec::new() },
            });
        }
        u32s(COPIED, 2 * N).fill(0xDEAD_BEEF);
        u64s(WRITTEN, 2).fill(0);
        ops.push(ListOp::Copy(BufferCopy {
            src: BUF,
            dst: BUF,
            src_offset: OUT[0] as u64,
            dst_offset: COPIED as u64,
            len: (4 * N) as u64,
            overlapping: false,
        }));
        let writes = [ValueWrite { buffer: BUF, bytes: 8, offset: WRITTEN as u64, value: 0x0123_4567_89ab_cdef }];
        let env = Env {
            heaps: Heaps { resources: Some((BUF, HEAP as u64)), samplers: Some((BUF, SAMPLERS as u64)) },
            scratch: Some(Scratch { buffer: BUF, offset: SCRATCH as u64, len: 64 }),
            widest: 1 << 20,
        };
        let locate = |a: u64| (gpu..gpu + REGION as u64).contains(&a).then(|| (BUF, a - gpu));
        // Title addresses here are offsets in the region.
        let title = |a: u64| (a < REGION as u64).then_some((BUF, a));
        let recs = records(&ops, &writes, env, locate, title).map_err(|e| format!("encode: {e:?}"))?;
        println!("list: {} ops encoded as {} records ({} bytes)", ops.len(), recs.len(), recs.iter().map(Record::size).sum::<usize>());

        let t = Instant::now();
        for r in &recs {
            c.push(r);
        }
        let f = c.commit();
        c.wait(f, T)?;
        let us = t.elapsed().as_secs_f64() * 1e6;

        let step = |v: &[u32]| -> Vec<u32> { v.iter().enumerate().map(|(i, &v)| v.wrapping_mul(3).wrapping_add(i as u32)).collect() };
        let want0 = step(u32s(INPUT, N));
        let want1 = step(&want0);
        let mut failures = 0;
        let want2 = vec![0xDEAD_BEEF; N];
        let want_copy = want0.clone();
        for (i, want) in [want0, want1, want2].iter().enumerate() {
            let got = u32s(OUT[i], N);
            let wrong = got.iter().zip(want).filter(|(g, w)| g != w).count();
            let past = u32s(OUT[i] + 4 * N, N).iter().filter(|&&w| w != 0xDEAD_BEEF).count();
            let ok = wrong == 0 && past == 0;
            let what = if i == 0 { "dispatch" } else { "indirect" };
            println!("{what} {i}: {} - {wrong} of {N} words wrong, {past} written past the view", if ok { "OK" } else { "FAIL" });
            if !ok {
                println!("    got  {:x?}\n    want {:x?}", &got[..8], &want[..8]);
                failures += 1;
            }
        }
        let bits = u32s(BITMAP, VIEW_WRITES_BYTES / 4);
        let set: Vec<usize> = (0..VIEW_WRITES_BYTES * 8 - 32).filter(|&b| bits[b / 32] >> (b % 32) & 1 != 0).take(16).collect();
        println!("write marks: bits {set:?} ({})", if set == [5] { "OK" } else { "FAIL" });
        let copied = u32s(COPIED, N) == &want_copy[..] && u32s(COPIED + 4 * N, N).iter().all(|&w| w == 0xDEAD_BEEF);
        let written = u64s(WRITTEN, 2) == [0x0123_4567_89ab_cdef, 0];
        println!("copy: {}, value write: {}", if copied { "OK" } else { "FAIL" }, if written { "OK" } else { "FAIL" });
        failures += u32::from(!copied) + u32::from(!written);
        let clamped = u32s(SCRATCH, 8).to_vec();
        let ok = clamped[..3] == [1, 1, 1] && clamped[4..7] == [0, 1, 1];
        println!("clamped records: {:?} {:?} ({})", &clamped[..3], &clamped[4..7], if ok { "OK" } else { "FAIL" });
        failures += u32::from(!ok);
        failures += u32::from(set != [5]);
        println!("list ran in {us:.0} us (push, commit, wait)");
        if let Some(e) = c.shared().error() {
            println!("Mac side reported: {e}");
            failures += 1;
        }
        c.push(&Record::resident(BUF, false));
        c.push(&Record::free_buffer(BUF));
        let f = c.commit();
        c.wait(f, T)?;
        Ok(failures)
    }
}
