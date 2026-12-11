//! Record candidate consumers of the existing title visibility-query results.
//! Observe the order of ready chunks, which the submit worker can coalesce
//! into one Metal command buffer. Shader loads and CPU loads through persistent
//! maps are outside this census.

use crate::metal::stream::Stream;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

#[derive(Clone, Copy)]
pub(crate) struct Region {
    start: u64,
    end: u64,
}

impl Region {
    pub(crate) fn new(start: u64, bytes: u64) -> Option<Self> {
        if start == 0 || bytes == 0 {
            return None;
        }
        start.checked_add(bytes).map(|end| Self { start, end })
    }

    pub(crate) fn buffer(base: u64, len: u64, offset: u64, bytes: u64) -> Option<Self> {
        if base == 0 || offset.checked_add(bytes)? > len {
            return None;
        }
        Self::new(base.checked_add(offset)?, bytes)
    }

    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Use {
    BufferCopy,
    IndirectRecords,
    IndirectCount,
    PredicateSlot,
}

#[derive(Clone, Copy)]
struct Site {
    word: usize,
    region: Region,
    buffer: Buffer,
}

#[derive(Clone, Copy)]
struct Buffer {
    object: usize,
    base: u64,
}

#[derive(Clone, Copy)]
struct Predicate {
    object: usize,
    offset: u64,
    local: bool,
}

impl Predicate {
    fn matches(self, buffer: Buffer, resolved: Region) -> bool {
        self.object == buffer.object
            && buffer
                .base
                .checked_add(self.offset)
                .and_then(|start| Region::new(start, 8))
                .is_some_and(|read| resolved.start <= read.start && read.end <= resolved.end)
    }
}

#[derive(Default)]
pub(crate) struct SegmentTrace {
    resolves: Vec<Site>,
    predicate_slots: Vec<Predicate>,
}

impl SegmentTrace {
    pub(crate) fn resolve(&mut self, word: usize, region: Region, object: usize, base: u64) {
        self.resolves.push(Site {
            word,
            region,
            buffer: Buffer { object, base },
        });
    }

    pub(crate) fn predicate_slot(&mut self, object: usize, offset: u64) {
        let mut predicate = Predicate {
            object,
            offset,
            local: false,
        };
        predicate.local = self
            .resolves
            .iter()
            .any(|q| predicate.matches(q.buffer, q.region));
        self.predicate_slots.push(predicate);
    }
}

#[derive(Clone, Copy, Default)]
struct Counts {
    after_resolve_in_segment: u64,
    earlier_segment_same_recording: u64,
    other_recording_same_queue: u64,
    other_title_queue: u64,
    same_batch: u64,
}

#[derive(Clone, Copy)]
struct Queued {
    region: Region,
    buffer: Buffer,
    recording: u64,
    queue: usize,
    batch: u64,
    frame: u64,
}

#[derive(Default)]
struct Census {
    recent: VecDeque<Queued>,
    uses: [Counts; 4],
    declared_read_maps: u64,
    expired_regions: u64,
}

static CENSUS: LazyLock<Mutex<Census>> = LazyLock::new(Mutex::default);
const RECENT_LIMIT: usize = 256;
const RECENT_FRAMES: u64 = 120;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = super::on()
            && std::env::var("VICTORY_METAL_QUERY_CONSUMERS").as_deref() == Ok("1");
        if enabled {
            tracing::info!(
                "VICTORY_METAL_QUERY_CONSUMERS=1: recording buffer references and Map hints for recent submitted resolves"
            );
        }
        enabled
    })
}

pub(crate) fn id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Census {
    fn expire(&mut self, frame: u64) {
        while self
            .recent
            .front()
            .is_some_and(|q| frame.saturating_sub(q.frame) > RECENT_FRAMES)
        {
            self.recent.pop_front();
            self.expired_regions += 1;
        }
    }

    fn observe(
        &mut self,
        recording: u64,
        queue: usize,
        batch: u64,
        follows_resolve_in_segment: bool,
        prior: Option<Queued>,
        usage: Use,
    ) {
        let counts = &mut self.uses[usage as usize];
        if follows_resolve_in_segment {
            counts.after_resolve_in_segment += 1;
            counts.same_batch += 1;
        } else if let Some(prior) = prior {
            if prior.recording == recording {
                counts.earlier_segment_same_recording += 1;
            } else if prior.queue == queue {
                counts.other_recording_same_queue += 1;
            } else {
                counts.other_title_queue += 1;
            }
            counts.same_batch += u64::from(prior.batch == batch);
        }
    }

    fn remember(&mut self, entry: Queued) {
        if self.recent.len() == RECENT_LIMIT {
            self.recent.pop_front();
            self.expired_regions += 1;
        }
        self.recent.push_back(entry);
    }
}

/// Called for ready segments in submission order, after remapping their words.
/// A producer's placeholder is a completion write. A reference in the same
/// ready chunk cannot observe the new result through normal GPU execution.
/// Separate chunks may also be coalesced by the submit worker before commit.
pub(crate) fn submitted(
    batch: u64,
    recording: u64,
    queue: usize,
    frame: u64,
    trace: Option<&SegmentTrace>,
    stream: &Stream,
    words: &[u64],
) {
    if batch == 0 {
        return;
    }
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    census.expire(frame);
    if census.recent.is_empty() && trace.is_none_or(|t| t.resolves.is_empty()) {
        return;
    }
    stream.visibility_query_inputs(words, |word, usage, region| {
        let after_resolve = trace.is_some_and(|t| {
            t.resolves
                .iter()
                .any(|q| q.word <= word && region.overlaps(q.region))
        });
        let prior = census
            .recent
            .iter()
            .rev()
            .find(|q| region.overlaps(q.region))
            .copied();
        census.observe(recording, queue, batch, after_resolve, prior, usage);
    });
    if let Some(trace) = trace {
        for predicate in &trace.predicate_slots {
            let prior = census
                .recent
                .iter()
                .rev()
                .find(|q| predicate.matches(q.buffer, q.region))
                .copied();
            census.observe(
                recording,
                queue,
                batch,
                predicate.local,
                prior,
                Use::PredicateSlot,
            );
        }
        for resolve in &trace.resolves {
            census.remember(Queued {
                region: resolve.region,
                buffer: resolve.buffer,
                recording,
                queue,
                batch,
                frame,
            });
        }
    }
}

/// A Map read-range hint overlapping bytes from an earlier queued resolve.
/// The callback never reads the result buffer or observes CPU consumption.
pub(crate) fn mapped(region: Region, frame: u64) {
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    census.expire(frame);
    if census.recent.iter().any(|q| region.overlaps(q.region)) {
        census.declared_read_maps += 1;
    }
}

pub(super) fn report(frame: u64, started_frame: u64) {
    if !on() {
        return;
    }
    let (uses, declared_read_maps, expired_regions) = {
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut census.uses),
            std::mem::take(&mut census.declared_read_maps),
            std::mem::take(&mut census.expired_regions),
        )
    };
    let use_names = [
        "buffer_copy",
        "indirect_records",
        "indirect_count",
        "unsupported_predicate_shaped_slot",
    ];
    for (usage, counts) in use_names.into_iter().zip(uses) {
        tracing::info!(
            usage,
            started_frame,
            frame,
            after_resolve_in_segment = counts.after_resolve_in_segment,
            earlier_segment_same_recording = counts.earlier_segment_same_recording,
            other_recording_same_queue = counts.other_recording_same_queue,
            other_title_queue = counts.other_title_queue,
            same_ready_chunk_pending_completion = counts.same_batch,
            "metal: guest visibility query possible reference"
        );
    }
    tracing::info!(
        started_frame,
        frame,
        declared_read_maps,
        expired_regions,
        persistent_cpu_reads = "unknown",
        "metal: guest visibility query Map census"
    );
}
