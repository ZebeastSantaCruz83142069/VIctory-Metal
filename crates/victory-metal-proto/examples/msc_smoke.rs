//! The first end-to-end run of our emitter's DXIL through Metal Shader Converter on the GPU,
//! over the bridge (docs/metal/BINDING_SYNC.md, "Measured: first end-to-end shader").
//!   msc_smoke.exe <smoke.metallib> <smoke.desc>   (Windows paths)
//! Built and run by tools/metal/msc-smoke/run.sh, which first makes both files with the
//! Mac-side tool there.
//!
//! One VirtualAlloc region plays title memory, wrapped by one canonical NoCopy buffer:
//! the resource descriptor heap (IRDescriptorTableEntry per slot), the sampler heap, the
//! top-level argument buffer laid out as MSC's reflection says, the write-mark table and
//! bitmap our emitter's write marks need, and the input and output data. The program
//! (tools/metal/msc-smoke/src/main.rs) reads the raw SRV at table +1 and writes
//! out[i] = 3 * in[i] + i through the raw UAV at table +2; the table is user data 0.

#[cfg(not(windows))]
fn main() {
    eprintln!("msc_smoke runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Binding, Client, Record};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    /// `kIRDescriptorHeapBindPoint`, `kIRSamplerHeapBindPoint`, `kIRArgumentBufferBindPoint`
    /// (metal_irconverter_runtime.h:732-735).
    const HEAP_INDEX: u32 = 0;
    const SAMPLER_INDEX: u32 = 1;
    const TOP_LEVEL_INDEX: u32 = 2;
    /// `victory_shader::emit::VIEW_MARK_NONE`, `VIEW_WRITES_BYTES`.
    const MARK_NONE: u32 = u32::MAX;
    const VIEW_WRITES_BYTES: usize = (1 << 22 | 1 << 21) / 8 + 4 * (1 << 16) + 4;

    // The region's layout (byte offsets).
    const HEAP: usize = 0;
    const SLOTS: usize = 16;
    const SAMPLERS: usize = 0x1000;
    const TOP_LEVEL: usize = 0x2000;
    const MARKS: usize = 0x3000;
    const INPUT: usize = 0x1_0000;
    const OUTPUT: usize = 0x2_0000;
    const BITMAP: usize = 0x10_0000;
    const REGION: usize = 4 << 20;
    const N: usize = 64;

    struct Desc {
        entry: String,
        threads: [u32; 3],
        top_level_bytes: usize,
        params: Vec<(String, usize, usize)>,
    }

    fn desc(text: &str) -> Result<Desc, String> {
        let mut d = Desc {
            entry: String::new(),
            threads: [0; 3],
            top_level_bytes: 0,
            params: Vec::new(),
        };
        for line in text.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            let num = |i: usize| {
                w.get(i)
                    .and_then(|v| v.parse::<usize>().ok())
                    .ok_or(format!("bad desc line: {line}"))
            };
            match w.first().copied() {
                Some("entry") => d.entry = w.get(1).ok_or("entry")?.to_string(),
                Some("threads") => d.threads = [num(1)? as u32, num(2)? as u32, num(3)? as u32],
                Some("top_level_bytes") => d.top_level_bytes = num(1)?,
                Some("param") => {
                    d.params
                        .push((w.get(1).ok_or("param")?.to_string(), num(2)?, num(3)?))
                }
                _ => {}
            }
        }
        Ok(d)
    }

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nMSC SMOKE PASS");
                0
            }
            Ok(n) => {
                println!("\nMSC SMOKE FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nMSC SMOKE ERROR: {e}");
                2
            }
        }
    }

    fn run() -> Result<u32, String> {
        let mut args = std::env::args().skip(1);
        let (lib_path, desc_path) = (
            args.next()
                .ok_or("usage: msc_smoke.exe <metallib> <desc>")?,
            args.next().ok_or("no desc")?,
        );
        let metallib = std::fs::read(&lib_path).map_err(|e| format!("{lib_path}: {e}"))?;
        let d =
            desc(&std::fs::read_to_string(&desc_path).map_err(|e| format!("{desc_path}: {e}"))?)?;
        println!(
            "entry {} threads {:?}, top-level {} bytes: {:?}",
            d.entry, d.threads, d.top_level_bytes, d.params
        );
        if d.top_level_bytes > MARKS - TOP_LEVEL {
            return Err("top-level argument buffer larger than its room".into());
        }

        let t = Instant::now();
        let mut c = Client::connect(Duration::from_secs(15))?;
        println!(
            "connected to {} after {:.0} ms",
            c.shared().device(),
            t.elapsed().as_secs_f64() * 1e3
        );
        // MSC_SMOKE_DXIL (a Windows path): convert the DXIL on the Mac side
        // with the same root signature, instead of loading the metallib.
        if let Ok(dxil_path) = std::env::var("MSC_SMOKE_DXIL") {
            let dxil = std::fs::read(&dxil_path).map_err(|e| format!("{dxil_path}: {e}"))?;
            use victory_metal_proto::RootParam;
            const VOLATILE: u32 = 2;
            let params = [
                RootParam {
                    kind: RootParam::CONSTANTS,
                    register: 0,
                    space: 0,
                    value: 4,
                    visibility: 0,
                },
                RootParam {
                    kind: RootParam::SRV,
                    register: 2,
                    space: 2,
                    value: VOLATILE,
                    visibility: 0,
                },
                RootParam {
                    kind: RootParam::UAV,
                    register: 1,
                    space: 2,
                    value: VOLATILE,
                    visibility: 0,
                },
            ];
            let answer = Box::new(0u64);
            let t = Instant::now();
            c.push(&Record::make_compute_dxil(
                1,
                0xc00,
                &params,
                &[],
                &dxil,
                &*answer as *const u64 as u64,
            ));
            let f = c.commit();
            c.wait(f, T)?;
            // SAFETY: written by the Mac side before the commit completed.
            let got = unsafe { std::ptr::read_volatile(&*answer) };
            println!(
                "pipeline from DXIL ({} bytes) on the Mac side: answer {got}, {:.1} ms",
                dxil.len(),
                t.elapsed().as_secs_f64() * 1e3
            );
        } else {
            c.push(&Record::make_library(1, &metallib));
            c.push(&Record::make_compute(1, 1, &d.entry));
        }
        let f = c.commit();
        c.wait(f, T)?;
        if let Some(e) = c.shared().error() {
            return Err(format!("library or pipeline: {e}"));
        }

        // SAFETY: plain allocation, checked.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                REGION,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        if base.is_null() {
            return Err("VirtualAlloc".into());
        }
        let reply = Box::new(0u64);
        let reply_at = &*reply as *const u64 as u64;
        const BUF: u32 = 10;
        c.push(&Record::make_buffer_reply(
            BUF,
            base as u64,
            REGION as u64,
            reply_at,
        ));
        c.push(&Record::resident(BUF, true));
        let f = c.commit();
        c.wait(f, T)?;
        // SAFETY: written by the Mac side before the commit completed.
        let gpu = unsafe { (&*reply as *const u64).read_volatile() };
        println!("canonical buffer: {REGION} bytes at {base:p}, gpu address {gpu:#x}");
        if gpu == 0 {
            return Err("no buffer".into());
        }

        // SAFETY: every offset below lies in the committed region.
        let at = |off: usize| unsafe { base.add(off) };
        // SAFETY: as above; the ranges used at once do not overlap, and the GPU touches them
        // only between a dispatch and the wait for its commit.
        let u32s = |off: usize, n: usize| unsafe {
            std::slice::from_raw_parts_mut(at(off) as *mut u32, n)
        };
        // SAFETY: as above.
        let u64s = |off: usize, n: usize| unsafe {
            std::slice::from_raw_parts_mut(at(off) as *mut u64, n)
        };

        let mut failures = 0;
        // Table offsets (user data 0, bytes: index × 32, emit/mod.rs:11-18): 0 reads slot 1 and
        // writes slot 2; 64 reads slot 3 and writes slot 4.
        for (case, table, seed) in [(0, 0u32, 7u32), (1, 64, 1_000_003)] {
            let (srv, uav) = (table as usize / 32 + 1, table as usize / 32 + 2);
            // Inputs and outputs: a block of their own per slot.
            let (input, output) = (INPUT + case * 0x1000, OUTPUT + case * 0x1000);
            u32s(input, N)
                .iter_mut()
                .enumerate()
                .for_each(|(i, w)| *w = seed.wrapping_add(i as u32 * 1000));
            u32s(output, N).fill(0xDEAD_BEEF);
            u32s(output + 4 * N, N).fill(0xDEAD_BEEF); // past the view: must stay
            // Heap: everything null, then the two raw views (gpuVA, textureViewID 0, metadata
            // = byte length; IRDescriptorTableSetBuffer, metal_irconverter_runtime.h:846).
            let heap = u64s(HEAP, 3 * SLOTS);
            heap.fill(0);
            for (slot, off) in [(srv, input), (uav, output)] {
                heap[3 * slot] = gpu + off as u64;
                heap[3 * slot + 2] = (4 * N) as u64;
            }
            // Write marks (emit/mod.rs:175-190): two dwords per heap index, base bit and
            // phase; the UAV marks bit 5 (phase 0x100: bytes 0..0xff00 all land there).
            let marks = u32s(MARKS, 2 * SLOTS);
            marks.fill(MARK_NONE);
            marks[2 * uav] = 5;
            marks[2 * uav + 1] = 0x100;
            u32s(BITMAP, VIEW_WRITES_BYTES / 4).fill(0);
            // Top-level argument buffer, from the reflection's layout.
            u32s(TOP_LEVEL, d.top_level_bytes / 4).fill(0);
            for (name, off, size) in &d.params {
                match (name.as_str(), size) {
                    ("user_data", _) => u32s(TOP_LEVEL + off, 1)[0] = table,
                    ("view_marks", 8) => u64s(TOP_LEVEL + off, 1)[0] = gpu + MARKS as u64,
                    ("view_writes", 8) => u64s(TOP_LEVEL + off, 1)[0] = gpu + BITMAP as u64,
                    _ => return Err(format!("no value for root parameter {name}")),
                }
            }
            let binds = [
                Binding {
                    buffer: BUF,
                    index: HEAP_INDEX,
                    offset: HEAP as u64,
                },
                Binding {
                    buffer: BUF,
                    index: SAMPLER_INDEX,
                    offset: SAMPLERS as u64,
                },
                Binding {
                    buffer: BUF,
                    index: TOP_LEVEL_INDEX,
                    offset: TOP_LEVEL as u64,
                },
            ];
            let t = Instant::now();
            c.push(&Record::dispatch(1, [1, 1, 1], d.threads, &binds, 0, &[]));
            let f = c.commit();
            c.wait(f, T)?;
            let us = t.elapsed().as_secs_f64() * 1e6;
            let got = u32s(output, N);
            let want: Vec<u32> = u32s(input, N)
                .iter()
                .enumerate()
                .map(|(i, &v)| v.wrapping_mul(3).wrapping_add(i as u32))
                .collect();
            let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            let past = u32s(output + 4 * N, N)
                .iter()
                .filter(|&&w| w != 0xDEAD_BEEF)
                .count();
            let bits = u32s(BITMAP, VIEW_WRITES_BYTES / 4);
            let set: Vec<usize> = (0..VIEW_WRITES_BYTES * 8 - 32)
                .filter(|&b| bits[b / 32] >> (b % 32) & 1 != 0)
                .take(16)
                .collect();
            let ok = wrong == 0 && past == 0 && set == [5];
            println!(
                "case {case} (table offset {table}: SRV slot {srv}, UAV slot {uav}): {} - {wrong} of {N} words wrong, {past} written past the view, marked bits {set:?}, {us:.0} us",
                if ok { "OK" } else { "FAIL" }
            );
            if !ok {
                println!("    got  {:x?}\n    want {:x?}", &got[..8], &want[..8]);
                failures += 1;
            }
        }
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
