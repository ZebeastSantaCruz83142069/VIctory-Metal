//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! The title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed here ([`convolve`]): reverb, and the speakers in
//! the world (TVs, phone calls), whose sound goes through the DSP alone.
//! `VICTORY_DSP_CONVOLVE=0` turns that off.
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; their outputs are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};

use super::xasync::{E_INVALIDARG, E_OUTOFMEMORY, E_POINTER};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

/// Whether mono convolutions are computed (`VICTORY_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `VICTORY_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("VICTORY_DSP_GAIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GAIN)
    })
}

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

/// Whether mono convolutions run on a DSP worker thread of their own, off
/// The title's audio thread (`VICTORY_DSP_ASYNC=1`; unset or `0`: on the
/// caller's thread before `XDspSubmitCommand` returns).
fn async_dsp_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSP_ASYNC").is_some_and(|v| v == "1"))
}

/// Whether a command's scale goes from `gains[0]` to `gains[1]` across its
/// block (`VICTORY_DSP_RAMP=1`); unset or `0`, the whole block takes
/// `gains[0]`, and a change of scale steps at the block's edge.
fn ramp_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSP_RAMP").is_some_and(|v| v == "1"))
}

/// One block's convolution with the command's scales.
fn convolve_block(convolver: &mut convolve::Convolver, input: &[f32], output: &mut [f32], frames: u32, channels: u32, gains: [f32; 2]) {
    if ramp_on() {
        convolver.process(input, output, gain());
        ramp(output, frames, channels, gains);
    } else {
        convolver.process(input, output, gains[0] * gain());
    }
}

struct DspJob {
    convolver: Arc<Mutex<Option<convolve::Convolver>>>,
    in_flight: Arc<(Mutex<u32>, Condvar)>,
    status: usize,
    input: usize,
    output: usize,
    samples: usize,
    frames: u32,
    channels: u32,
    gains: [f32; 2],
    ticket: u32,
}

fn dsp_worker() -> &'static mpsc::Sender<DspJob> {
    static WORKER: OnceLock<mpsc::Sender<DspJob>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<DspJob>();
        let _ = std::thread::Builder::new()
            .name("victory DSP worker".into())
            .spawn(move || {
                #[cfg(windows)]
                super::apu::promote_audio_thread("dsp-worker");
                while let Ok(job) = rx.recv() {
                    run_dsp_job(&job);
                    let (lock, cv) = &*job.in_flight;
                    let mut n = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *n -= 1;
                    if *n == 0 {
                        cv.notify_all();
                    }
                }
            });
        tx
    })
}

fn run_dsp_job(job: &DspJob) {
    let mut guard = job.convolver.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(convolver) = guard.as_mut() {
        // SAFETY: title input/output buffers remain live until `status.completed` advances.
        let (input, output) = unsafe {
            (
                std::slice::from_raw_parts(job.input as *const f32, job.samples),
                std::slice::from_raw_parts_mut(job.output as *mut f32, job.samples),
            )
        };
        convolve_block(convolver, input, output, job.frames, job.channels, job.gains);
    }
    fence(Ordering::Release);
    // SAFETY: `Stream::status` stays allocated until `XDspDeactivate` drains `in_flight`.
    let status = unsafe { &mut *(job.status as *mut Status) };
    // SAFETY: volatile writes observed by title polling threads.
    unsafe {
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, job.ticket);
    }
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    /// Set for a stream whose convolution is computed.
    convolver: Arc<Mutex<Option<convolve::Convolver>>>,
    /// Number of queued async DSP commands for this stream; `XDspDeactivate`
    /// waits until this reaches zero before dropping `status`.
    in_flight: Arc<(Mutex<u32>, Condvar)>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir, ir_floats) = (desc.ir, desc.ir_floats);
    let convolver = if convolve_on() && kind == CONVOLUTION && channels == 1 && frames == 0x400 && !ir.is_null() {
        // SAFETY: the title's description says the impulse response holds this many floats.
        convolve::Convolver::new(unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) })
    } else {
        None
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = convolver.is_some(),
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolver: Arc::new(Mutex::new(convolver)),
        in_flight: Arc::new((Mutex::new(0), Condvar::new())),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // Wait for any async DSP commands on this stream before dropping `status`.
    let (lock, cv) = &*stream.in_flight;
    let mut n = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = cv.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// `XDspCommand`'s scales: frame `i` of the block is multiplied by
/// `begin + i * (end - begin) / frames` (both 1.0: unchanged).
fn ramp(output: &mut [f32], frames: u32, channels: u32, [begin, end]: [f32; 2]) {
    if (begin, end) == (1.0, 1.0) || frames == 0 {
        return;
    }
    let step = (end - begin) / frames as f32;
    let channels = channels.max(1) as usize;
    for (i, frame) in output.chunks_mut(channels).enumerate() {
        let scale = begin + i as f32 * step;
        frame.iter_mut().for_each(|s| *s *= scale);
    }
}

/// Completes the command at once: its output block is the convolution where
/// it is computed, silence otherwise.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    super::apu::promote_audio_thread("dsp-caller");
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;
    let status_ptr = (&raw mut *stream.status) as usize;
    let next = stream.status.submitted.wrapping_add(1);
    let has_convolver = stream
        .convolver
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    if !command.output.is_null() && !command.input.is_null() && has_convolver {
        #[cfg(windows)]
        let t0 = super::apu::audio_diag_on().then(std::time::Instant::now);
        if async_dsp_on() {
            // SAFETY: volatile write visible to title polling threads.
            unsafe { std::ptr::write_volatile(&mut stream.status.submitted, next) };
            {
                let (lock, _) = &*stream.in_flight;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            }
            let job = DspJob {
                convolver: Arc::clone(&stream.convolver),
                in_flight: Arc::clone(&stream.in_flight),
                status: status_ptr,
                input: command.input as usize,
                output: command.output as usize,
                samples,
                frames: stream.frames,
                channels: stream.channels,
                gains: command.gains,
                ticket: next,
            };
            let _ = dsp_worker().send(job);
            if !ticket.is_null() {
                // SAFETY: optional out parameter.
                unsafe { ticket.write(next) };
            }
            #[cfg(windows)]
            if let Some(t0) = t0 {
                let us = t0.elapsed().as_micros() as u64;
                super::apu::DSP_DIAG_CMDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                super::apu::DSP_DIAG_US.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
                super::apu::DSP_DIAG_MAX_US.fetch_max(us, std::sync::atomic::Ordering::Relaxed);
            }
            return S_OK;
        }
        // SAFETY: the title's input and output buffers each hold one block of the stream.
        let (input, output) = unsafe {
            (std::slice::from_raw_parts(command.input, samples), std::slice::from_raw_parts_mut(command.output, samples))
        };
        let mut guard = stream.convolver.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(convolver) = guard.as_mut() {
            convolve_block(convolver, input, output, stream.frames, stream.channels, command.gains);
        }
        drop(guard);
        #[cfg(windows)]
        if let Some(t0) = t0 {
            let us = t0.elapsed().as_micros() as u64;
            super::apu::DSP_DIAG_CMDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            super::apu::DSP_DIAG_US.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
            super::apu::DSP_DIAG_MAX_US.fetch_max(us, std::sync::atomic::Ordering::Relaxed);
        }
    } else if !command.output.is_null() {
        // SAFETY: the title's output buffer holds one block of the stream.
        unsafe { std::ptr::write_bytes(command.output, 0, samples) };
    }
    let status = &mut *stream.status;
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_is_computed() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), 0x10_0000, 24, 0x80, 1, &mut dsp), S_OK);
        // a response of one sample, 0.5, two samples late
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let command = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!((output[n] - want).abs() < 1e-4, "sample {n}: {} vs {want}", output[n]);
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_scale_ramps_across_the_block() {
        let mut block = vec![1.0f32; 0x400];
        ramp(&mut block, 0x400, 1, [1.0, 0.0]);
        for (n, &s) in block.iter().enumerate() {
            assert!((s - (1.0 - n as f32 / 0x400 as f32)).abs() < 1e-6, "sample {n}: {s}");
        }
        let mut stereo = vec![2.0f32; 8];
        ramp(&mut stereo, 4, 2, [0.0, 1.0]);
        assert_eq!(stereo, [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5]);
        let mut unchanged = vec![3.0f32; 4];
        ramp(&mut unchanged, 4, 1, [1.0, 1.0]);
        assert_eq!(unchanged, [3.0; 4]);
    }

    #[test]
    fn a_mono_convolution_runs_asynchronously() {
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let convolver = Arc::new(Mutex::new(convolve::Convolver::new(&ir)));
        let in_flight = Arc::new((Mutex::new(1u32), Condvar::new()));
        let mut status = Box::new(Status {
            submitted: 1,
            completed: 0,
            reserved: 0,
            result: S_OK,
        });
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let job = DspJob {
            convolver,
            in_flight: Arc::clone(&in_flight),
            status: (&raw mut *status) as usize,
            input: input.as_ptr() as usize,
            output: output.as_mut_ptr() as usize,
            samples: 0x400,
            frames: 0x400,
            channels: 1,
            // Equal scales: the same block with the ramp on or off.
            gains: [0.5, 0.5],
            ticket: 1,
        };
        dsp_worker().send(job).unwrap();
        let (lock, cv) = &*in_flight;
        let mut n = lock.lock().unwrap();
        while *n > 0 {
            n = cv.wait(n).unwrap();
        }
        assert_eq!(status.completed, 1);
        assert_eq!(status.result, S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain() * 0.5;
            assert!((output[n] - want).abs() < 1e-3, "sample {n}: {} vs {want}", output[n]);
        }
    }
}
