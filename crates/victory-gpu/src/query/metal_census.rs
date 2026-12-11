//! Count visibility queries on the native Metal path, retaining the
//! current query answers. Disabled unless VICTORY_METAL_QUERY_CENSUS=1.

use crate::object::This;
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) mod consumers;

const EVERY: Duration = Duration::from_secs(10);
const KINDS: [&str; 2] = ["occlusion", "binary occlusion"];

#[derive(Default)]
struct Tally {
    begins: u64,
    ends: u64,
    resolve_calls: u64,
    requested_queries: u64,
    invalid_destinations: u64,
    default_heap_queries: u64,
    readback_heap_queries: u64,
    other_heap_queries: u64,
}

#[derive(Default)]
struct Census {
    start: Option<(Instant, u64)>,
    by_kind: [Tally; KINDS.len()],
}

static CENSUS: LazyLock<Mutex<Census>> = LazyLock::new(Mutex::default);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_QUERY_CENSUS").is_ok_and(|value| value == "1");
        if on {
            tracing::info!("VICTORY_METAL_QUERY_CENSUS=1: counting occlusion queries every 10 s");
        }
        on
    })
}

fn with_tally(kind: u32, note: impl FnOnce(&mut Tally)) {
    if (kind as usize) < KINDS.len() && on() {
        let mut census = CENSUS.lock().unwrap_or_else(|error| error.into_inner());
        note(&mut census.by_kind[kind as usize]);
    }
}

pub(crate) fn begin(kind: u32) {
    with_tally(kind, |tally| tally.begins += 1);
}

pub(crate) fn end(kind: u32) {
    with_tally(kind, |tally| tally.ends += 1);
}

pub(crate) fn resolve(
    kind: u32,
    count: u32,
    buffer: This,
    offset: u64,
    destination: Option<(*mut u8, u64)>,
) {
    with_tally(kind, |tally| {
        let queries = u64::from(count);
        tally.resolve_calls += 1;
        tally.requested_queries += queries;
        let valid = destination.is_some_and(|(at, len)| {
            !at.is_null()
                && offset.is_multiple_of(8)
                && offset
                    .checked_add(queries * 8)
                    .is_some_and(|end| end <= len)
        });
        if !valid {
            tally.invalid_destinations += 1;
            return;
        }
        match crate::resource::buffer_heap_kind(buffer) {
            1 => tally.default_heap_queries += queries,
            3 => tally.readback_heap_queries += queries,
            _ => tally.other_heap_queries += queries,
        }
    });
}

pub(crate) fn present(frame: u64) {
    if !on() {
        return;
    }
    let (started_frame, seconds, counts) = {
        let mut census = CENSUS.lock().unwrap_or_else(|error| error.into_inner());
        let now = Instant::now();
        let (started, started_frame) = *census.start.get_or_insert((now, frame));
        let elapsed = now.duration_since(started);
        if elapsed < EVERY {
            return;
        }
        census.start = Some((now, frame));
        (
            started_frame,
            elapsed.as_secs_f64(),
            std::mem::take(&mut census.by_kind),
        )
    };
    for (kind, tally) in KINDS.into_iter().zip(counts) {
        tracing::info!(
            kind,
            started_frame,
            frame,
            seconds,
            begins = tally.begins,
            ends = tally.ends,
            resolve_calls = tally.resolve_calls,
            requested_queries = tally.requested_queries,
            invalid_destinations = tally.invalid_destinations,
            default_heap_queries = tally.default_heap_queries,
            readback_heap_queries = tally.readback_heap_queries,
            other_heap_queries = tally.other_heap_queries,
            "metal: guest visibility query census"
        );
    }
    consumers::report(frame, started_frame);
}
