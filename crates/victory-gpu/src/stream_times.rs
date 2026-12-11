//! mac: where the streaming bursts' CPU time goes (`VICTORY_METAL_STREAM_TIMES=1`, `VICTORY_GPU=metal`; diagnostics,
//! off by default).
//!
//! In the cell's opening cutscene the GPU takes 55-100 ms a frame, which would run it at about 10 fps, but it runs at
//! 3-11 fps (harness ASTRA-LOG, 3 December): the frame summary's `upload_ms` (the textures the heaps view, brought up
//! to date before a frame's first submission, `metal::queue::upload_viewed`) is 20-130 ms a frame there, and the
//! longest frames take 500-870 ms while draws wait for pipelines being made (`pipeline::make`). Every 5 s this says,
//! for the viewed textures' refresh: how many frames refreshed, the time scanning the viewed list, taking dirty pages
//! and checksums (one thread), and detiling into staging (rayon), the textures viewed, listed, and with work, and the
//! bytes copied; and for pipelines: the time draws waited for them, how many waits ran out of the frame's budget, how
//! many were made and the time their makers took. It also counts lookups that found a pending Metal pipeline,
//! including recording-time probes. Off: one load of a `OnceLock` where each is counted.
//!
//! Plain std, so its tests run everywhere.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Microseconds draws have waited for pipelines since the start, over all threads, kept whether or not the times are
/// on (the slow-frame line, `metal::Metal::present`).
static WAITED_TOTAL_US: AtomicU64 = AtomicU64::new(0);

pub(crate) fn add_waited_total(us: u64) {
    WAITED_TOTAL_US.fetch_add(us, Relaxed);
}

pub(crate) fn waited_total_us() -> u64 {
    WAITED_TOTAL_US.load(Relaxed)
}

/// Whether the times are kept.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_STREAM_TIMES").is_ok_and(|v| v.trim() == "1"))
}

/// Refreshes, then microseconds scanning, taking, detiling; textures viewed (last), listed, with work; bytes copied;
/// the longest refresh (us).
static REFRESH: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Dirty pages of already uploaded textures that were hashed, and those whose hash had changed.
static PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Batches of texture requests, and requests in those batches.
static BATCHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Mip refresh demands that bypassed a check made earlier in the same frame.
static MIP_FOLLOWUPS: AtomicU64 = AtomicU64::new(0);
/// Lookups that found the Metal pipeline was still being made.
static PENDING_PIPELINE_LOOKUPS: AtomicU64 = AtomicU64::new(0);
/// Microseconds draws waited for pipelines, waits that used up the frame's budget, pipelines made, microseconds
/// making them.
static PIPELINES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// One refresh of the viewed textures (`metal::texture::refresh_viewed`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn refresh(scan_us: u64, take_us: u64, detile_us: u64, viewed: u64, listed: u64, work: u64, bytes: u64) {
    REFRESH[0].fetch_add(1, Relaxed);
    REFRESH[1].fetch_add(scan_us, Relaxed);
    REFRESH[2].fetch_add(take_us, Relaxed);
    REFRESH[3].fetch_add(detile_us, Relaxed);
    REFRESH[4].store(viewed, Relaxed);
    REFRESH[5].fetch_add(listed, Relaxed);
    REFRESH[6].fetch_add(work, Relaxed);
    REFRESH[7].fetch_add(bytes, Relaxed);
    REFRESH[8].fetch_max(scan_us + take_us + detile_us, Relaxed);
}

/// A texture's dirty pages (`MetalTexture::detile_dirty_inner`): `hashed` of them, `changed` since their last hash.
pub(crate) fn pages(hashed: u64, changed: u64) {
    PAGES[0].fetch_add(hashed, Relaxed);
    PAGES[1].fetch_add(changed, Relaxed);
}

/// A nonempty group passed to the write watch by the experimental texture take.
pub(crate) fn texture_batch(requests: usize) {
    BATCHES[0].fetch_add(1, Relaxed);
    BATCHES[1].fetch_add(requests as u64, Relaxed);
}

pub(crate) fn mip_followup() {
    MIP_FOLLOWUPS.fetch_add(1, Relaxed);
}

/// A draw's wait for a pipeline (`pipeline::make::wait`): `us`, and whether the frame's budget ran out.
pub(crate) fn waited(us: u64, ran_out: bool) {
    PIPELINES[0].fetch_add(us, Relaxed);
    PIPELINES[1].fetch_add(u64::from(ran_out), Relaxed);
}

pub(crate) fn pending_pipeline_lookup() {
    PENDING_PIPELINE_LOOKUPS.fetch_add(1, Relaxed);
}

/// A pipeline made in `us` (`pipeline::make::Pending::make`).
pub(crate) fn made(us: u64) {
    PIPELINES[2].fetch_add(1, Relaxed);
    PIPELINES[3].fetch_add(us, Relaxed);
}

/// The 5 s line (from the frame summary), over `frames` frames.
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    let r: [u64; 9] = std::array::from_fn(|i| if i == 4 { REFRESH[i].load(Relaxed) } else { REFRESH[i].swap(0, Relaxed) });
    let p: [u64; 4] = std::array::from_fn(|i| PIPELINES[i].swap(0, Relaxed));
    let pages: [u64; 2] = std::array::from_fn(|i| PAGES[i].swap(0, Relaxed));
    let batches = BATCHES[0].swap(0, Relaxed);
    let requests = BATCHES[1].swap(0, Relaxed);
    if batches > 0 || requests > 0 {
        tracing::info!(batches, requests, "metal: viewed texture batched takes (5 s)");
    }
    let per = |us: u64| us as f64 / 1e3 / frames.max(1.0);
    tracing::info!(
        refreshes = r[0],
        scan_ms_per_frame = format_args!("{:.1}", per(r[1])),
        take_ms_per_frame = format_args!("{:.1}", per(r[2])),
        detile_ms_per_frame = format_args!("{:.1}", per(r[3])),
        longest_refresh_ms = format_args!("{:.1}", r[8] as f64 / 1e3),
        viewed = r[4],
        listed = r[5],
        with_work = r[6],
        copied_mib = r[7] >> 20,
        pages_hashed = pages[0],
        pages_changed = pages[1],
        mip_followups = MIP_FOLLOWUPS.swap(0, Relaxed),
        pipeline_wait_ms_per_frame = format_args!("{:.1}", per(p[0])),
        budget_ran_out = p[1],
        pending_pipeline_lookups = PENDING_PIPELINE_LOOKUPS.swap(0, Relaxed),
        pipelines_made = p[2],
        making_ms = p[3] / 1000,
        "metal: streaming (5 s): viewed textures' refresh and pipeline waits"
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn counts_add_up_and_reset() {
        super::refresh(1000, 2000, 3000, 50, 10, 4, 1 << 20);
        super::refresh(1000, 0, 0, 60, 5, 0, 0);
        super::waited(500, true);
        super::pending_pipeline_lookup();
        super::made(7000);
        super::pages(10, 3);
        super::pages(5, 0);
        assert_eq!(super::REFRESH[0].load(super::Relaxed), 2);
        assert_eq!(super::REFRESH[4].load(super::Relaxed), 60);
        assert_eq!(super::REFRESH[8].load(super::Relaxed), 6000);
        assert_eq!(super::PIPELINES[1].load(super::Relaxed), 1);
        assert_eq!(super::PENDING_PIPELINE_LOOKUPS.swap(0, super::Relaxed), 1);
        assert_eq!((super::PAGES[0].load(super::Relaxed), super::PAGES[1].load(super::Relaxed)), (15, 3));
    }
}
