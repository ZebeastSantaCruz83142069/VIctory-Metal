//! `VICTORY_METAL_EVICT_SWEEP_MS=<ms>` measures the texture sweep before a
//! present. It includes housekeeping and dropping the Rust texture objects.
//! The completed-resource reaper runs later. Bytes are texture estimates.

use std::sync::{Mutex, OnceLock};

const WINDOW_US: u64 = 5_000_000;
const EXCEPTION_LIMIT: u64 = 4;

#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
    /// All table entries examined, including targets that were skipped.
    pub(super) examined: u64,
    /// Estimated bytes of the scanned non-target entries.
    pub(super) examined_bytes: u64,
    /// Cold, unreferenced candidates from the read-locked snapshot.
    pub(super) eligible: u64,
    pub(super) eligible_bytes: u64,
    /// Entries actually removed after rechecking under the write lock.
    pub(super) removed: u64,
    pub(super) removed_bytes: u64,
}

impl Counts {
    fn add(&mut self, from: Self) {
        self.examined += from.examined;
        self.examined_bytes += from.examined_bytes;
        self.eligible += from.eligible;
        self.eligible_bytes += from.eligible_bytes;
        self.removed += from.removed;
        self.removed_bytes += from.removed_bytes;
    }
}

#[derive(Clone, Copy)]
struct Sample {
    frame: u64,
    start_us: u64,
    end_us: u64,
    counts: Counts,
}

impl Sample {
    fn duration_us(self) -> u64 {
        self.end_us - self.start_us
    }
}

#[derive(Default)]
struct Window {
    first_frame: u64,
    last_frame: u64,
    start_us: u64,
    end_us: u64,
    sweeps: u64,
    total_us: u64,
    max_us: u64,
    max_frame: u64,
    exceptional: u64,
    exceptional_suppressed: u64,
    counts: Counts,
}

fn record(
    window: &mut Option<Window>,
    sample: Sample,
    threshold_us: u64,
) -> (bool, Option<Window>) {
    let current = window.get_or_insert_with(|| Window {
        first_frame: sample.frame,
        start_us: sample.start_us,
        ..Window::default()
    });
    current.first_frame = current.first_frame.min(sample.frame);
    current.last_frame = current.last_frame.max(sample.frame);
    current.start_us = current.start_us.min(sample.start_us);
    current.end_us = current.end_us.max(sample.end_us);
    let duration_us = sample.duration_us();
    if current.sweeps == 0 || duration_us > current.max_us {
        current.max_us = duration_us;
        current.max_frame = sample.frame;
    }
    current.sweeps += 1;
    current.total_us += duration_us;
    current.counts.add(sample.counts);

    let mut log_exception = false;
    if duration_us >= threshold_us {
        if current.exceptional < EXCEPTION_LIMIT {
            current.exceptional += 1;
            log_exception = true;
        } else {
            current.exceptional_suppressed += 1;
        }
    }
    let closed = current.end_us - current.start_us >= WINDOW_US;
    (log_exception, if closed { window.take() } else { None })
}

fn parse_threshold_us(value: Option<&str>) -> Option<u64> {
    let ms = value?.trim().parse::<u64>().ok()?;
    ms.checked_mul(1000).filter(|&us| us > 0)
}

fn frame_clock_us() -> u64 {
    super::super::epoch().elapsed().as_micros() as u64
}

/// Dropping this records the whole sweep, including early returns and the
/// actual object drops. No clock or aggregate lock is touched when off.
pub(super) struct Sweep {
    frame: u64,
    start_us: u64,
    threshold_us: u64,
    pub(super) counts: Counts,
}

impl Sweep {
    pub(super) fn start(frame: u64) -> Option<Self> {
        static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
        let threshold_us = (*THRESHOLD.get_or_init(|| {
            parse_threshold_us(
                std::env::var("VICTORY_METAL_EVICT_SWEEP_MS")
                    .ok()
                    .as_deref(),
            )
        }))?;
        Some(Self {
            frame,
            start_us: frame_clock_us(),
            threshold_us,
            counts: Counts::default(),
        })
    }
}

impl Drop for Sweep {
    fn drop(&mut self) {
        static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
        let sample = Sample {
            frame: self.frame,
            start_us: self.start_us,
            end_us: frame_clock_us(),
            counts: self.counts,
        };
        let (log_exception, rolled) = {
            let mut window = WINDOW.lock().unwrap_or_else(|error| error.into_inner());
            record(&mut window, sample, self.threshold_us)
        };
        if log_exception {
            tracing::info!(
                frame = sample.frame,
                start_us = sample.start_us,
                end_us = sample.end_us,
                duration_us = sample.duration_us(),
                examined = sample.counts.examined,
                examined_bytes = sample.counts.examined_bytes,
                eligible = sample.counts.eligible,
                eligible_bytes = sample.counts.eligible_bytes,
                removed = sample.counts.removed,
                removed_bytes = sample.counts.removed_bytes,
                "metal: texture eviction sweep"
            );
        }
        if let Some(w) = rolled {
            tracing::info!(
                first_frame = w.first_frame,
                last_frame = w.last_frame,
                start_us = w.start_us,
                end_us = w.end_us,
                sweeps = w.sweeps,
                total_us = w.total_us,
                max_us = w.max_us,
                max_frame = w.max_frame,
                examined = w.counts.examined,
                examined_bytes = w.counts.examined_bytes,
                eligible = w.counts.eligible,
                eligible_bytes = w.counts.eligible_bytes,
                removed = w.counts.removed,
                removed_bytes = w.counts.removed_bytes,
                exceptional_suppressed = w.exceptional_suppressed,
                "metal: texture eviction sweeps"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(frame: u64, start_us: u64, duration_us: u64, counts: Counts) -> Sample {
        Sample {
            frame,
            start_us,
            end_us: start_us + duration_us,
            counts,
        }
    }

    #[test]
    fn only_positive_millisecond_thresholds_enable_the_sweep() {
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("-1"),
            Some("18446744073709551615"),
        ] {
            assert_eq!(parse_threshold_us(off), None);
        }
        assert_eq!(parse_threshold_us(Some(" 12 ")), Some(12_000));
    }

    #[test]
    fn window_keeps_fast_and_suppressed_sweeps_and_resets_its_log_budget() {
        let mut window = None;
        let counts = Counts {
            examined: 11,
            examined_bytes: 90,
            eligible: 3,
            eligible_bytes: 40,
            removed: 2,
            removed_bytes: 17,
        };
        let (log, rolled) = record(&mut window, sample(10, 0, 1000, Counts::default()), 5000);
        assert!(!log && rolled.is_none());
        for n in 0..EXCEPTION_LIMIT {
            let (log, rolled) = record(
                &mut window,
                sample(11 + n, 10_000 * n + 2000, 5000, counts),
                5000,
            );
            assert!(log && rolled.is_none());
        }
        let (log, rolled) = record(
            &mut window,
            sample(30, WINDOW_US - 6000, 7000, counts),
            5000,
        );
        assert!(!log);
        let w = rolled.unwrap();
        assert_eq!(
            (w.first_frame, w.last_frame, w.start_us, w.end_us),
            (10, 30, 0, WINDOW_US + 1000)
        );
        assert_eq!(
            (w.sweeps, w.total_us, w.max_us, w.max_frame),
            (6, 28_000, 7000, 30)
        );
        assert_eq!(w.exceptional_suppressed, 1);
        assert_eq!((w.counts.examined, w.counts.examined_bytes), (55, 450));
        assert_eq!((w.counts.eligible, w.counts.eligible_bytes), (15, 200));
        assert_eq!((w.counts.removed, w.counts.removed_bytes), (10, 85));
        assert!(window.is_none());
        assert!(
            record(
                &mut window,
                sample(31, WINDOW_US + 2000, 5000, counts),
                5000
            )
            .0
        );
    }
}
