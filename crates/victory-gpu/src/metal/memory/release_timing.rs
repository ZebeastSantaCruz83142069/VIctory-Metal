//! `VICTORY_METAL_COMPLETED_RELEASE_MS=<ms>` measures release batches in `memory::reap`.
//! Counts are attempts after the grave queue is drained. Five-second rollups are
//! emitted when the next batch starts a new window.

use std::sync::{Mutex, OnceLock};

const WINDOW_US: u64 = 5_000_000;
const DETAILS_PER_WINDOW: u32 = 4;

struct Probe {
    threshold_us: u64,
    window: Mutex<Window>,
}

pub(super) struct Timing {
    probe: &'static Probe,
    start_us: u64,
}

pub(super) struct Released {
    pub frame: u64,
    pub finished_frame: u64,
    pub done_serial: u64,
    pub handles: usize,
    pub mappings: usize,
    pub pinned: usize,
    pub handles_start_us: u64,
    pub handles_done_us: u64,
}

pub(super) fn now_us() -> u64 {
    super::super::epoch().elapsed().as_micros() as u64
}

fn threshold_us(value: &str) -> Option<u64> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|ms| *ms != 0)?
        .checked_mul(1000)
}

pub(super) fn start() -> Option<Timing> {
    static PROBE: OnceLock<Option<Probe>> = OnceLock::new();
    let probe = PROBE
        .get_or_init(|| {
            let threshold =
                threshold_us(&std::env::var("VICTORY_METAL_COMPLETED_RELEASE_MS").ok()?)?;
            tracing::info!(
                threshold_us = threshold,
                "metal: completed resource release timing enabled"
            );
            Some(Probe {
                threshold_us: threshold,
                window: Mutex::default(),
            })
        })
        .as_ref()?;
    Some(Timing {
        probe,
        start_us: now_us(),
    })
}

#[derive(Default)]
struct Window {
    first_frame: u64,
    last_frame: u64,
    start_us: u64,
    end_us: u64,
    total_us: u64,
    max_us: u64,
    max_frame: u64,
    batches: u64,
    handles: usize,
    mappings: usize,
    pinned: usize,
    details: u32,
    exceptional_suppressed: u64,
}

impl Window {
    fn add(
        &mut self,
        release: &Released,
        start_us: u64,
        end_us: u64,
        threshold_us: u64,
    ) -> (Option<Self>, bool) {
        let previous = (self.batches != 0 && end_us.saturating_sub(self.start_us) >= WINDOW_US)
            .then(|| std::mem::take(self));
        if self.batches == 0 {
            self.first_frame = release.frame;
            self.start_us = start_us;
            self.max_frame = release.frame;
        }
        let duration_us = end_us - start_us;
        self.first_frame = self.first_frame.min(release.frame);
        self.last_frame = self.last_frame.max(release.frame);
        self.start_us = self.start_us.min(start_us);
        self.end_us = self.end_us.max(end_us);
        self.batches += 1;
        self.handles += release.handles;
        self.mappings += release.mappings;
        self.pinned += release.pinned;
        self.total_us += duration_us;
        if duration_us > self.max_us {
            self.max_us = duration_us;
            self.max_frame = release.frame;
        }
        let detail = duration_us >= threshold_us && self.details < DETAILS_PER_WINDOW;
        self.details += u32::from(detail);
        self.exceptional_suppressed += u64::from(duration_us >= threshold_us && !detail);
        (previous, detail)
    }
}

impl Timing {
    pub(super) fn finish(self, release: Released) {
        let end_us = now_us();
        let (previous, detail) = self
            .probe
            .window
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add(&release, self.start_us, end_us, self.probe.threshold_us);
        if let Some(w) = previous {
            tracing::info!(
                first_frame = w.first_frame,
                last_frame = w.last_frame,
                start_us = w.start_us,
                end_us = w.end_us,
                batches = w.batches,
                total_us = w.total_us,
                max_us = w.max_us,
                max_frame = w.max_frame,
                handles = w.handles,
                mappings = w.mappings,
                pinned = w.pinned,
                exceptional_suppressed = w.exceptional_suppressed,
                "metal: completed resource releases"
            );
        }
        if detail {
            tracing::info!(
                frame = release.frame,
                finished_frame = release.finished_frame,
                done_serial = release.done_serial,
                start_us = self.start_us,
                end_us,
                duration_us = end_us - self.start_us,
                bookkeeping_us = release.handles_start_us - self.start_us,
                handle_us = release.handles_done_us - release.handles_start_us,
                mapping_us = end_us - release.handles_done_us,
                handles = release.handles,
                mappings = release.mappings,
                pinned = release.pinned,
                "metal: completed resource release"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn released(frame: u64) -> Released {
        Released {
            frame,
            finished_frame: frame - 1,
            done_serial: 50,
            handles: 2,
            mappings: 3,
            pinned: 1,
            handles_start_us: 0,
            handles_done_us: 0,
        }
    }

    #[test]
    fn threshold_only_enables_positive_representable_milliseconds() {
        for value in ["", "off", "0", "-5", "1ms", "18446744073709551615"] {
            assert_eq!(threshold_us(value), None, "{value}");
        }
        assert_eq!(threshold_us(" 10 "), Some(10_000));
    }

    #[test]
    fn window_bounds_details_and_preserves_the_peak() {
        let mut w = Window::default();
        for frame in 1..=6 {
            let (prior, detail) = w.add(&released(frame), 100, 100 + 100 * frame, 100);
            assert!(prior.is_none());
            assert_eq!(detail, frame <= 4);
        }
        let (prior, detail) = w.add(&released(7), WINDOW_US + 100, WINDOW_US + 120, 100);
        let prior = prior.unwrap();
        assert!(!detail);
        assert_eq!(
            (prior.first_frame, prior.last_frame, prior.max_frame),
            (1, 6, 6)
        );
        assert_eq!(
            (
                prior.batches,
                prior.total_us,
                prior.max_us,
                prior.exceptional_suppressed
            ),
            (6, 2100, 600, 2)
        );
        assert_eq!((prior.handles, prior.mappings, prior.pinned), (12, 18, 6));
        assert_eq!((w.batches, w.total_us, w.details), (1, 20, 0));
    }
}
