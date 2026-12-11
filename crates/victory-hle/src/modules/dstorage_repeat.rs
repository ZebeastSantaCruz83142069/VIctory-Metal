//! DirectStorage decode-reuse diagnostic. The bounded simulation retains keys and sizes.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct Key {
    pub file: u64,
    pub offset: u64,
    pub source_size: u32,
    pub dest_size: u32,
    pub intermediate_size: u32,
    pub transform: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Totals {
    pub completed: u64,
    pub repeats: u64,
    pub repeat_bytes: u64,
    pub decode_time: Duration,
    pub repeated_decode_time: Duration,
}

pub(super) struct Report {
    pub span: Duration,
    pub zlib: Totals,
    pub bcpack: Totals,
    pub key_count: usize,
    pub tracked_bytes: u64,
}

struct Census {
    keys: HashMap<Key, Instant>,
    order: VecDeque<Key>,
    tracked_bytes: u64,
    max_bytes: u64,
    max_keys: usize,
    start: Instant,
    zlib: Totals,
    bcpack: Totals,
}

impl Census {
    fn new(max_bytes: u64, max_keys: usize, now: Instant) -> Self {
        Self {
            keys: HashMap::new(),
            order: VecDeque::new(),
            tracked_bytes: 0,
            max_bytes,
            max_keys,
            start: now,
            zlib: Totals::default(),
            bcpack: Totals::default(),
        }
    }

    fn observe(
        &mut self,
        key: Key,
        started: Instant,
        elapsed: Duration,
        now: Instant,
    ) -> Option<Report> {
        let available = self.keys.get(&key);
        let hit = available.is_some_and(|&complete| complete <= started);
        let bytes = u64::from(key.dest_size);
        let totals = if key.transform & 0x1e != 0 {
            &mut self.bcpack
        } else {
            &mut self.zlib
        };
        totals.completed += 1;
        totals.decode_time += elapsed;
        if hit {
            totals.repeats += 1;
            totals.repeat_bytes += bytes;
            totals.repeated_decode_time += elapsed;
        } else if available.is_none() && bytes > 0 && bytes <= self.max_bytes && self.max_keys > 0 {
            while self.keys.len() == self.max_keys || self.tracked_bytes + bytes > self.max_bytes {
                let evicted = self.order.pop_front().expect("occupied cache at capacity");
                self.keys.remove(&evicted);
                self.tracked_bytes -= u64::from(evicted.dest_size);
            }
            self.keys.insert(key, now);
            self.order.push_back(key);
            self.tracked_bytes += bytes;
        }
        let span = now.saturating_duration_since(self.start);
        if span < Duration::from_secs(5) {
            return None;
        }
        self.start = now;
        Some(Report {
            span,
            zlib: std::mem::take(&mut self.zlib),
            bcpack: std::mem::take(&mut self.bcpack),
            key_count: self.keys.len(),
            tracked_bytes: self.tracked_bytes,
        })
    }
}

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VICTORY_DSTORAGE_REPEAT_CENSUS").is_some_and(|v| v == "1")
    })
}

pub(super) fn observe(key: Key, started: Instant, elapsed: Duration) -> Option<Report> {
    static CENSUS: OnceLock<Mutex<Census>> = OnceLock::new();
    let census = CENSUS.get_or_init(|| Mutex::new(Census::new(128 << 20, 32_768, Instant::now())));
    let mut census = census.lock().unwrap_or_else(|error| error.into_inner());
    census.observe(key, started, elapsed, Instant::now())
}

pub(super) fn timed<T>(elapsed: &mut Option<Duration>, decode: impl FnOnce() -> T) -> T {
    if let Some(total) = elapsed {
        let start = Instant::now();
        let value = decode();
        *total += start.elapsed();
        value
    } else {
        decode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(file: u64, transform: u8) -> Key {
        Key {
            file,
            offset: 32,
            source_size: 2,
            dest_size: 8,
            intermediate_size: 4,
            transform,
        }
    }

    #[test]
    fn only_an_earlier_completion_can_count_as_a_repeat() {
        let start = Instant::now();
        let first_done = start + Duration::from_secs(1);
        let elapsed = Duration::from_millis(4);
        let mut census = Census::new(16, 2, start);
        let a = key(1, 1);
        census.observe(a, start, elapsed, first_done);
        census.observe(a, start, elapsed, start + Duration::from_secs(3));
        let report = census
            .observe(a, first_done, elapsed, start + Duration::from_secs(5))
            .unwrap();
        assert_eq!(report.zlib.completed, 3);
        assert_eq!(report.zlib.repeats, 1);
        assert_eq!(report.zlib.repeated_decode_time, elapsed);
        assert_eq!(report.zlib.repeat_bytes, 8);
    }

    #[test]
    fn records_are_bounded_and_file_opens_are_distinct() {
        let epoch = Instant::now();
        let elapsed = Duration::from_millis(4);
        let mut census = Census::new(12, 4, epoch);
        let a = key(1, 2);
        let b = key(2, 2);
        census.observe(a, epoch, elapsed, epoch);
        census.observe(b, epoch, elapsed, epoch);
        let report = census
            .observe(a, epoch, elapsed, epoch + Duration::from_secs(5))
            .unwrap();
        assert_eq!(report.bcpack.completed, 3);
        assert_eq!(report.bcpack.repeats, 0);
        assert_eq!((report.key_count, report.tracked_bytes), (1, 8));
        assert!(census.keys.contains_key(&a));

        let mut limited = Census::new(256, 1, epoch);
        limited.observe(a, epoch, elapsed, epoch);
        limited.observe(b, epoch, elapsed, epoch);
        assert_eq!(limited.keys.len(), 1);
        assert!(limited.keys.contains_key(&b));
    }
}
