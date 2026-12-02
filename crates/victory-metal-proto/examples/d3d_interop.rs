//! GPU-side ordering between a real D3D12 queue (D3DMetal) and the native
//! queue in the same Wine process (docs/metal/DECISIONS.md D10):
//!   d3d_interop.exe <bridge.metallib, Windows path>
//! Built and run by tools/metal/interop/run.sh.
//!
//! The native side's buffers are views (`newBufferWithBytesNoCopy`) of the
//! mapped memory of D3D12 upload and readback buffers, so both queues work
//! on the same bytes. A: D3D12 copies 64 MiB into the readback buffer, then
//! the native queue adds 1 to it. B: the native queue writes the upload
//! buffer, then D3D12 copies it to the readback buffer. Each runs without
//! ordering first (races are expected and reported, not failed), then with
//! `AfterD3D` / `BeforeD3D`, where it must be exact.

#[cfg(not(windows))]
fn main() {
    eprintln!("d3d_interop runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(match win::run() {
        Ok(0) => {
            println!("\nINTEROP PASS");
            0
        }
        Ok(n) => {
            println!("\nINTEROP FAIL: {n} case(s)");
            1
        }
        Err(e) => {
            println!("\nINTEROP ERROR: {e}");
            2
        }
    });
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Binding, Client, Record};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 64 << 20;
    const WORDS: usize = LEN / 4;
    const CHECK: u32 = 1;
    const ADD: u32 = 2;

    fn pattern(i: usize, seed: u32) -> u32 {
        (i as u32).wrapping_mul(2654435761) ^ seed
    }

    struct D3d {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        alloc: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        value: u64,
        /// The CPU opens it: D3D12 work held behind it starts late.
        gate: ID3D12Fence,
        gates: u64,
    }

    impl D3d {
        fn new() -> windows::core::Result<D3d> {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: plain D3D12 calls with valid descriptions.
            unsafe {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
                let device = device.unwrap();
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })?;
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
                list.Close()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                Ok(D3d {
                    device,
                    queue,
                    alloc,
                    list,
                    fence,
                    value: 0,
                    gate,
                    gates: 0,
                })
            }
        }

        fn buffer(
            &self,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> windows::core::Result<(ID3D12Resource, *mut u32)> {
            let props = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: LEN as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            let mut p = std::ptr::null_mut();
            // SAFETY: plain D3D12 calls; the buffer stays mapped for the run.
            unsafe {
                self.device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )?;
                let r = r.unwrap();
                r.Map(0, None, Some(&mut p))?;
                Ok((r, p as *mut u32))
            }
        }

        /// Copies `from` into `to` on the D3D12 queue and signals; returns the
        /// value. With `gated`, the copy first waits for the gate, which
        /// [`D3d::open`] opens.
        fn copy_gated(
            &mut self,
            to: &ID3D12Resource,
            from: &ID3D12Resource,
            gated: bool,
        ) -> windows::core::Result<u64> {
            if gated {
                self.gates += 1;
                // SAFETY: plain call.
                unsafe { self.queue.Wait(&self.gate, self.gates)? };
            }
            self.copy(to, from)
        }

        fn open(&self) -> windows::core::Result<()> {
            // SAFETY: plain call.
            unsafe { self.gate.Signal(self.gates) }
        }

        /// Copies `from` into `to` on the D3D12 queue and signals; returns the value.
        fn copy(
            &mut self,
            to: &ID3D12Resource,
            from: &ID3D12Resource,
        ) -> windows::core::Result<u64> {
            // SAFETY: plain D3D12 calls; the allocator is idle (each copy is waited for).
            unsafe {
                self.alloc.Reset()?;
                self.list.Reset(&self.alloc, None)?;
                self.list.CopyBufferRegion(to, 0, from, 0, LEN as u64);
                self.list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
                self.value += 1;
                self.queue.Signal(&self.fence, self.value)?;
            }
            Ok(self.value)
        }

        fn wait(&self, value: u64) -> windows::core::Result<()> {
            // SAFETY: plain calls; the event lives across the wait.
            unsafe {
                if self.fence.GetCompletedValue() < value {
                    let e = CreateEventW(None, false, false, None)?;
                    self.fence.SetEventOnCompletion(value, e)?;
                    WaitForSingleObject(e, INFINITE);
                }
            }
            Ok(())
        }
    }

    use windows::core::Interface;

    fn words<'a>(p: *mut u32) -> &'a mut [u32] {
        // SAFETY: a mapped buffer of LEN bytes.
        unsafe { std::slice::from_raw_parts_mut(p, WORDS) }
    }

    pub fn run() -> Result<u32, String> {
        let lib_path = std::env::args()
            .nth(1)
            .ok_or("usage: d3d_interop.exe <bridge.metallib>")?;
        let metallib = std::fs::read(&lib_path).map_err(|e| format!("{lib_path}: {e}"))?;
        let e = |e: windows::core::Error| e.to_string();
        let mut d = D3d::new().map_err(e)?;
        let (up, up_p) = d
            .buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
            .map_err(e)?;
        let (rb, rb_p) = d
            .buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)
            .map_err(e)?;
        println!("D3D12 buffers mapped: upload {up_p:p}, readback {rb_p:p}");
        // A first copy, so D3DMetal's queue has committed and signalled once.
        let v = d.copy(&rb, &up).map_err(e)?;
        d.wait(v).map_err(e)?;

        let mut c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}", c.shared().device());
        c.push(&Record::make_library(1, &metallib));
        c.push(&Record::make_compute(CHECK, 1, "check"));
        c.push(&Record::make_compute(ADD, 1, "add1"));
        let (ub, rbb, bad) = (10u32, 11u32, 12u32);
        let badp = Box::leak(vec![0u32; 16384].into_boxed_slice());
        c.push(&Record::make_buffer(ub, up_p as u64, LEN as u64));
        c.push(&Record::make_buffer(rbb, rb_p as u64, LEN as u64));
        c.push(&Record::make_buffer(bad, badp.as_mut_ptr() as u64, 65536));
        let f = c.commit();
        c.wait(f, T)?;
        if let Some(err) = c.shared().error() {
            return Err(format!("setup: {err}"));
        }
        let groups = (WORDS as u32).div_ceil(256);
        // INTEROP_DELAY=1: a long dispatch on a buffer of our own between the
        // wait and the +1, to tell timing from visibility.
        let delay = std::env::var("INTEROP_DELAY").is_ok_and(|v| v == "1");
        let scratch = Box::leak(vec![0u32; WORDS].into_boxed_slice());
        c.push(&Record::make_buffer(
            13,
            scratch.as_mut_ptr() as u64,
            LEN as u64,
        ));
        let n = (WORDS as u32).to_le_bytes();
        let mut failures = 0;

        // A: D3D12 copy, then native +1 (INTEROP_REPEAT: the ordered case
        // that many times, to measure how often it goes wrong).
        let repeat = std::env::var("INTEROP_REPEAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1usize);
        let cases: Vec<bool> = std::iter::once(false)
            .chain(std::iter::repeat_n(true, repeat))
            .collect();
        for ordered in cases {
            words(up_p)
                .iter_mut()
                .enumerate()
                .for_each(|(i, w)| *w = pattern(i, 7));
            words(rb_p).fill(0);
            let t = Instant::now();
            // The copy waits 30 ms for the CPU: unordered, the native +1 runs first.
            let v = d.copy_gated(&rb, &up, true).map_err(e)?;
            if ordered {
                c.push(&Record::after_d3d());
            }
            if delay {
                for _ in 0..8 {
                    c.push(&Record::dispatch(
                        ADD,
                        [groups, 1, 1],
                        [256, 1, 1],
                        &[Binding {
                            buffer: 13,
                            index: 0,
                            offset: 0,
                        }],
                        2,
                        &n,
                    ));
                }
            }
            c.push(&Record::dispatch(
                ADD,
                [groups, 1, 1],
                [256, 1, 1],
                &[Binding {
                    buffer: rbb,
                    index: 0,
                    offset: 0,
                }],
                2,
                &n,
            ));
            let f = c.commit();
            std::thread::sleep(Duration::from_millis(30));
            d.open().map_err(e)?;
            c.wait(f, T)?;
            d.wait(v).map_err(e)?;
            let us = t.elapsed().as_secs_f64() * 1e6;
            let wrong = words(rb_p)
                .iter()
                .enumerate()
                .filter(|&(i, &w)| w != pattern(i, 7).wrapping_add(1))
                .count();
            // What the wrong words hold: the copy's value (the +1 ran before
            // it), 1 (the +1 ran on zeros, the copy never landed), or other.
            let (mut copy_only, mut ones, mut other, mut first, mut last) =
                (0, 0, 0, usize::MAX, 0);
            for (i, &w) in words(rb_p).iter().enumerate() {
                if w != pattern(i, 7).wrapping_add(1) {
                    if w == pattern(i, 7) {
                        copy_only += 1
                    } else if w == 1 {
                        ones += 1
                    } else {
                        other += 1
                    }
                    first = first.min(i);
                    last = i;
                }
            }
            if wrong != 0 {
                println!(
                    "    wrong words: {copy_only} hold the copy only, {ones} hold 1, {other} other; indices {first}..={last}"
                );
            }
            let name = if ordered {
                "A: D3D12 copy, AfterD3D, native +1"
            } else {
                "A: D3D12 copy, native +1, no ordering"
            };
            if ordered {
                println!(
                    "{name:<48} {} {wrong} of {WORDS} words wrong, {us:.0} us",
                    if wrong == 0 { "OK  " } else { "FAIL" }
                );
                failures += (wrong != 0) as u32;
            } else {
                println!(
                    "{name:<48} INFO {wrong} of {WORDS} words wrong (a race is expected), {us:.0} us"
                );
            }
        }

        // B: native writes the upload buffer, then D3D12 copies it.
        for ordered in [false, true] {
            words(up_p).fill(0);
            words(rb_p).fill(0);
            let mut p = [0u8; 8];
            p[..4].copy_from_slice(&9u32.to_le_bytes());
            p[4..].copy_from_slice(&n);
            let t = Instant::now();
            // `check` writes f(pattern) = pattern*3+1 everywhere (and counts mismatches, ignored here).
            c.push(&Record::dispatch(
                CHECK,
                [groups, 1, 1],
                [256, 1, 1],
                &[
                    Binding {
                        buffer: ub,
                        index: 0,
                        offset: 0,
                    },
                    Binding {
                        buffer: bad,
                        index: 1,
                        offset: 0,
                    },
                ],
                2,
                &p,
            ));
            let queued = if ordered {
                c.commit_before_d3d(T)?
            } else {
                c.commit();
                false
            };
            let v = d.copy(&rb, &up).map_err(e)?;
            d.wait(v).map_err(e)?;
            let f = c.commit();
            c.wait(f, T)?;
            let us = t.elapsed().as_secs_f64() * 1e6;
            let wrong = words(rb_p)
                .iter()
                .enumerate()
                .filter(|&(i, &w)| w != pattern(i, 9).wrapping_mul(3).wrapping_add(1))
                .count();
            let name = if ordered {
                "B: native write, BeforeD3D, D3D12 copy"
            } else {
                "B: native write, D3D12 copy, no ordering"
            };
            if ordered {
                let ok = queued && wrong == 0;
                println!(
                    "{name:<48} {} {wrong} of {WORDS} words wrong, wait queued {queued}, {us:.0} us",
                    if ok { "OK  " } else { "FAIL" }
                );
                failures += (!ok) as u32;
            } else {
                println!(
                    "{name:<48} INFO {wrong} of {WORDS} words wrong (a race is expected), {us:.0} us"
                );
            }
        }
        if let Some(err) = c.shared().error() {
            println!("Mac side reported: {err}");
            failures += 1;
        }
        Ok(failures)
    }
}
