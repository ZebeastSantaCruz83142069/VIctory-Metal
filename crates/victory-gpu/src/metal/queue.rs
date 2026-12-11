//! mac: the title's queues on Metal (`VICTORY_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::hold::{Held, Item, World};
use crate::list::metal::Segment;
use crate::object::This;
use crate::queue::Written;

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures).
    segments: Vec<Arc<Segment>>,
    /// Actual snapshotted textures, retained through the copy's GPU completion.
    snapshots: Vec<Arc<super::gamemv::Pair>>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
}

/// Bottom-of-pipe writes and fence signals already submitted to Metal's single
/// FIFO command queue but not yet paid to CPU memory / `crate::fence`.
/// Visible only to `pump()`'s GPU-to-GPU dependency checks so dependent work
/// streams onto the GPU without waiting for a CPU completion round-trip.
struct PendingEntry {
    id: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

fn record_pending(writes: Vec<(u64, Written, usize)>, signals: Vec<(usize, u64)>) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back(PendingEntry { id, writes, signals });
    id
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.retain(|e| !ids.contains(&e.id));
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(&(at, what, bytes)) = e.writes.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(match what {
                Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

struct State {
    held: Held<Arc<Segment>>,
}

enum BatchWords {
    Owned(Vec<u64>),
    Recorded(Arc<Segment>),
}

impl BatchWords {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Owned(words) => words,
            Self::Recorded(segment) => segment.stream.words(),
        }
    }

    /// Coalescing can extend the batch at its head. A recorded stream stays
    /// immutable because the title may execute that list again.
    fn make_owned(&mut self) -> &mut Vec<u64> {
        if let Self::Recorded(segment) = self {
            let words = segment.stream.words().to_vec();
            MATERIALIZED_WORDS.fetch_add(words.len() as u64, Ordering::Relaxed);
            *self = Self::Owned(words);
        }
        let Self::Owned(words) = self else { unreachable!() };
        words
    }
}

/// `VICTORY_METAL_BORROW_STREAM=1`: send unchanged single-segment batches
/// over the submit queue with their recorded words and argument storage.
fn borrow_stream() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    const SWITCH: &str = "VICTORY_METAL_BORROW_STREAM";
    let on = *ON.get_or_init(|| crate::switch::on(SWITCH));
    crate::ab::flag(SWITCH, on, |v| crate::switch::value_is_on(Some(v.as_ref())))
}

static BORROWED_WORDS: AtomicU64 = AtomicU64::new(0);
static MATERIALIZED_WORDS: AtomicU64 = AtomicU64::new(0);

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: BatchWords,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        overlay: Option<Arc<super::texture::MetalTexture>>,
    },
    /// A synchronous layer/refit present claims its captures at this FIFO boundary.
    FramegenBoundary(std::sync::mpsc::SyncSender<Option<Arc<super::gamemv::Pair>>>),
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits()`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn record_committed_token(seq: u64, serial: u64) {
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

struct CompletionState {
    /// By serial, in order.
    owed: VecDeque<(u64, Owed)>,
    last: u64,
    /// An ordered drain is still applying downloads, writes and signals.
    paying: bool,
}

impl CompletionState {
    fn take_finished(&mut self, done: u64, ordered: bool) -> Vec<Owed> {
        if self.paying {
            return Vec::new();
        }
        let mut finished = Vec::new();
        while self.owed.front().is_some_and(|(serial, _)| *serial <= done) {
            finished.push(self.owed.pop_front().unwrap().1);
        }
        self.paying = ordered && !finished.is_empty();
        finished
    }

    /// Empty batches and fence signals can pay on the submit thread once both
    /// the GPU and earlier CPU writes have finished.
    fn can_pay_immediately(&self, completed: u64) -> bool {
        !self.paying && self.owed.is_empty() && completed >= self.last
    }
}

static STATE: Mutex<State> = Mutex::new(State { held: Held::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState> =
    Mutex::new(CompletionState { owed: VecDeque::new(), last: 0, paying: false });
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// While work stays held, the completion thread tests it again this often: a
/// title's CPU store may let it go with no call of ours (titles wait for the GPU
/// by reading a fence's memory), as the D3D12 path's 2 ms timer does.
const HELD_POLL: Duration = Duration::from_millis(1);
const IDLE_POLL: Duration = Duration::from_millis(50);
static HOLDING: AtomicBool = AtomicBool::new(false);
/// Pieces of held work the completion thread's 1 ms test has run.
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_METAL_HELD_POLL=1`: while work is held behind a wait, the completion thread
/// tests it every millisecond instead of every 50, and a fence's CPU Signal and a read of its completed value run
/// held work that is ready (`crate::queue::pump_held`). Off unless set.
pub(crate) fn held_poll() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_HELD_POLL"))
}

/// Pieces run by the 1 ms test since the last call (`VICTORY_METAL_HELD_POLL`).
pub(crate) fn take_poll_runs() -> u64 {
    POLL_RUNS.swap(0, Ordering::Relaxed)
}

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `victory metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`) and caps async presents at 1.
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    // mac: the auto-exposure's step (`VICTORY_EXPOSURE_REALTIME`).
    crate::exposure_rate::presented(crate::exposure_rate::PresentEvent::MetalForward);
    let Some(m) = super::metal() else {
        return;
    };
    crate::query::metal_census::present(frame);
    present_ahead(m);
    if !m.has_layer() || frame.is_multiple_of(super::REFIT) {
        let snapshot = if super::gamemv::enabled() {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            enqueue_submit(SubmitJob::FramegenBoundary(tx));
            rx.recv().ok().flatten()
        } else {
            flush_submits();
            None
        };
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        m.present(frame, size, tex_h, ov_h, snapshot.as_ref().map_or([0; 2], |p| p.handles()));
        return;
    }
    {
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        while *pending >= 1 {
            pending = crate::cv::wait_watched(&PRESENT_CV, pending);
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay });
}

/// `VICTORY_METAL_PRESENT_AHEAD` (off by default; 9 Dec): how far the title
/// runs ahead of the GPU. `count` logs, every 300 presents, how many of the
/// title's earlier frames the GPU still had to finish when it presented the
/// next one: each is another frame time between a button and the screen.
/// `<n>` (0..3) also waits in the present until at most `n` earlier frames are
/// left (at most 250 ms a present), so the title starts its next frame later
/// and closer to the GPU; while the GPU is the bottleneck it stays busy.
fn present_ahead_mode() -> Option<Option<usize>> {
    static MODE: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("VICTORY_METAL_PRESENT_AHEAD").ok()?;
        let mode = match v.trim() {
            "count" => Some(None),
            v => v.parse::<usize>().ok().filter(|n| *n <= 3).map(Some),
        };
        if let Some(limit) = mode {
            tracing::info!(?limit, "VICTORY_METAL_PRESENT_AHEAD: earlier frames the GPU has still to finish at each present");
        }
        mode
    })
}

struct Ahead {
    /// Submission tokens at the last presents, oldest first.
    tokens: VecDeque<u64>,
    /// Presents by how many earlier frames were unfinished: 0, 1, 2, 3 or more.
    counts: [u64; 4],
    waited_ns: u64,
    waits: u64,
    timeouts: u64,
    presents: u64,
}

static AHEAD: Mutex<Ahead> =
    Mutex::new(Ahead { tokens: VecDeque::new(), counts: [0; 4], waited_ns: 0, waits: 0, timeouts: 0, presents: 0 });

fn present_ahead(m: &super::Metal) {
    let Some(limit) = present_ahead_mode() else { return };
    let now_token = pending_token();
    let mut a = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let unfinished = a.tokens.iter().filter(|t| !token_finished(**t)).count();
    a.counts[unfinished.min(3)] += 1;
    // Tokens only grow, so "at most n unfinished" is "the (n+1)th newest finished".
    if let Some(n) = limit
        && unfinished > n
        && let Some(&token) = a.tokens.iter().rev().nth(n)
        && let Some(serial) = serial_for_token(token)
    {
        let started = std::time::Instant::now();
        if m.wait(serial, std::time::Duration::from_millis(250)) < serial {
            a.timeouts += 1;
        }
        advance_finished_tokens();
        a.waited_ns += started.elapsed().as_nanos() as u64;
        a.waits += 1;
    }
    a.tokens.push_back(now_token);
    while a.tokens.len() > 4 {
        a.tokens.pop_front();
    }
    a.presents += 1;
    if a.presents.is_multiple_of(300) {
        tracing::info!(
            "VICTORY_METAL_PRESENT_AHEAD {} presents: earlier frames unfinished at the present 0: {}, 1: {}, 2: {}, 3+: {}; \
             waited {} times, {:.1} ms a present, {} timed out",
            a.presents, a.counts[0], a.counts[1], a.counts[2], a.counts[3], a.waits,
            a.waited_ns as f64 / 1e6 / 300.0, a.timeouts
        );
        (a.counts, a.waited_ns, a.waits, a.timeouts) = ([0; 4], 0, 0, 0);
    }
}

/// Diagnostic (`VICTORY_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SYNC"))
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        }
        _ => {}
    }
    q.push_back(job);
    SUBMIT_CV.notify_one();
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = crate::cv::wait(cv, done);
    }
}

/// Pays what each finished serial owes outside the queue lock. A drain can
/// spend several milliseconds writing texture readbacks before its fence signals.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let done = m.completed();
    static ORDERED: OnceLock<bool> = OnceLock::new();
    let ordered = *ORDERED.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_CPU_COMPLETION_ORDER");
        if on {
            tracing::info!("metal: CPU completion writes and signals are applied in submission order");
        }
        on
    });
    let finished = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).take_finished(done, ordered);
    if finished.is_empty() {
        return false;
    }
    for owed in finished {
        pay(owed);
    }
    if ordered {
        COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).paying = false;
        OWING.notify_one();
    }
    true
}

fn pay(owed: Owed) {
    let mut texbacks = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for (address, what, bytes) in owed.writes {
        what.write(address as *mut u8, bytes);
    }
    for (fence, value) in owed.signals {
        crate::fence::set(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
}

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
fn pump(s: &mut State) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(Arc<Segment>, bool)>| {
        use crate::query::metal_census::consumers as query_consumers;
        let query_batch = if query_consumers::on() { query_consumers::id() } else { 0 };
        let mut query_scopes = (query_batch != 0 && crate::query::shadow_visibility())
            .then(query_consumers::ReadyScopes::default);
        let may_borrow = items.len() == 1 && borrow_stream();
        let mut recorded = None;
        let mut batch_words: Vec<u64> = Vec::new();
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        // Hold `BUILDING.read()` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write()` before sampling `pending_token()`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        // `VICTORY_METAL_PUMP_WRAP_CACHE`; dropped before `_building`.
        let _wrap_cache = super::memory::pump_wrap_cache().then(super::memory::WrapCacheGuard::enter);
        for (segment, need_barrier) in items {
            let mut note_query_consumers = |words: &[u64]| {
                if query_batch != 0 {
                    query_consumers::submitted(
                        query_batch, segment.query_recording,
                        segment.title_queue.load(Ordering::Relaxed), crate::frame::current(),
                        segment.query_trace.as_deref(), &segment.stream, words, query_scopes.as_mut(),
                    );
                }
            };
            o.writes.extend_from_slice(&segment.after);
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.push(super::Stream::BARRIER_WORD);
            }
            if has_commands && queue_chains() != 0 {
                let q = segment.title_queue.load(Ordering::Relaxed);
                let kind = if q != 0 { u64::from(crate::queue::kind_of(q as crate::object::This)) } else { 0 };
                let flags = u64::from(!segment.waits.is_empty()) | (u64::from(need_barrier) << 1);
                batch_words.extend_from_slice(&[super::Stream::CHAIN_WORD, chain_of(q), kind, flags]);
            }
            if has_commands {
                // Depth/stencil textures with compute-writable twins: bring the side
                // this segment's first use needs up to date in submission order.
                let mut prelude = super::Stream::default();
                for u in &segment.twin_uses {
                    let Some(newer) = u.depth.twin_newer() else { continue };
                    let (to_depth, after) =
                        crate::list::metal::twin_submitted(u.first, u.late, u.last, newer.load(Ordering::Relaxed));
                    newer.store(after, Ordering::Relaxed);
                    if let Some(to_depth) = to_depth {
                        u.depth.record_twin_sync(to_depth, &mut prelude);
                    }
                }
                // `VICTORY_METAL_LATE_COPY_SOURCE`: the textures its copies
                // read, from title memory as it is now.
                for t in &segment.copy_sources {
                    if let Some(staging) = t.refresh_now(crate::frame::current(), &mut prelude) {
                        o.staging.push(staging);
                    }
                }
                if !prelude.is_empty() {
                    batch_words.extend_from_slice(prelude.sealed());
                }
                // The title addresses it names, where they are mapped now;
                // skip re-resolution when no active mapping changed since recording
                // (segment.pins already holds every wrap resolved at recording time).
                let resolved = if segment.move_epoch != 0
                    && !segment.pins.had_miss
                    && segment.move_epoch == super::memory::move_epoch()
                {
                    None
                } else {
                    let (res, resolved_pins) = super::memory::collecting(|| {
                        segment.stream.resolved(|va, len, root_view| {
                            if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                        })
                    });
                    o.pins.extend_from(resolved_pins);
                    res
                };
                segment.expand_rects();
                let words = resolved.as_ref().map_or_else(|| segment.stream.words(), |(w, _)| w.as_slice());
                note_query_consumers(words);
                if segment.framegen_taps.is_empty() {
                    if may_borrow && batch_words.is_empty() && resolved.is_none() {
                        recorded = Some(segment.clone());
                    } else {
                        batch_words.extend_from_slice(words);
                    }
                } else {
                    super::gamemv::append(&segment.framegen_taps, words, &mut batch_words, &mut o.snapshots);
                }
                if let Some((_, b)) = resolved {
                    keep_bytes.push(b);
                }
                any_commands = true;
            } else {
                note_query_consumers(&[]);
            }
            o.segments.push(segment);
        }
        if !o.writes.is_empty() {
            let pid = record_pending(o.writes.clone(), Vec::new());
            o.pending_ids.push(pid);
        }
        let words = if let Some(segment) = recorded {
            BORROWED_WORDS.fetch_add(segment.stream.words().len() as u64, Ordering::Relaxed);
            BatchWords::Recorded(segment)
        } else {
            BatchWords::Owned(batch_words)
        };
        enqueue_submit(SubmitJob::Batch { seq: 0, words, keep_bytes, owed: o });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `victory metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(Arc<Segment>, bool)>| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        let mut chunk: Vec<(Arc<Segment>, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if w > 0 && non_empty > 0 && (seg.own_submission || non_empty >= max_segs || words + w > max_words) {
                submit_chunk(std::mem::take(&mut chunk));
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk);
        }
    };
    let mut run = |_queue: usize, segments: Vec<Arc<Segment>>| {
        submit_batch(segments.into_iter().map(|s| (s, false)).collect());
    };
    let mut run_joined = |_queue: Option<usize>, segments: Vec<(Arc<Segment>, bool)>| {
        submit_batch(segments);
    };
    let leaves = |s: &Arc<Segment>, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64))?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(Arc<Segment>, bool)], _next: &Arc<Segment>| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), vec![(f, value)]);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&Arc<Segment>]| false;
    let pumped = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
        }),
    });
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding && held_poll() {
        OWING.notify_one();
    }
    pumped.pieces
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.writes.extend(o.writes);
            last.signals.extend(o.signals);
            last.pending_ids.extend(o.pending_ids);
            last.segments.extend(o.segments);
            last.snapshots.extend(o.snapshots);
            last.pins.extend_from(o.pins);
            last.staging.extend(o.staging);
        }
        _ => owed.push_back((serial, o)),
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    workers();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    super::pages::drain_bitmap();
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    crate::descriptor::sync_heaps();
    crate::descriptor::metal::refresh_shadow_typed();
    upload_viewed();
    complete();
    let kind = (crate::queue::kind_of(queue) as usize).min(3);
    let mut s = state();
    for &list in lists {
        for segment in crate::list::metal::segments(list) {
            segment.title_queue.store(queue as usize, Ordering::Relaxed);
            BY_KIND[kind][0].fetch_add(1, Ordering::Relaxed);
            BY_KIND[kind][1].fetch_add(segment.stream.words().len() as u64, Ordering::Relaxed);
            if !segment.waits.is_empty() {
                BY_KIND[kind][2].fetch_add(1, Ordering::Relaxed);
            }
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    pump(&mut s);
    drop(s);
    report_by_kind();
}

/// `VICTORY_METAL_QUEUE_CHAINS`: each segment's commands are preceded by a chain command (`Kind::Chain`: the
/// title queue's chain index, its D3D12 list type, flags bit 0 the segment waits for something, bit 1 a barrier
/// before it). `=diag`: the bridge only accounts GPU time by title queue (`VICTORY_METAL_GPU_TIMES`). 0 (unset): no
/// chain commands. Harness gapbench7: the M1 Max overlaps latency-bound compute with render passes when no fence
/// separates them, and the title's compute queue (~8 % of its command words) is independent of its direct queue
/// except at fences.
fn queue_chains() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_QUEUE_CHAINS").as_deref() {
        Ok("diag") => 2,
        Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v))) => 1,
        _ => 0,
    })
}

/// A small index per title queue (first seen first, up to 4; later ones share the last).
fn chain_of(queue: usize) -> u64 {
    static CHAINS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let mut c = CHAINS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = c.iter().position(|&q| q == queue) {
        return i as u64;
    }
    if c.len() < 4 {
        c.push(queue);
        return (c.len() - 1) as u64;
    }
    3
}

/// Segments, command words and segments with waits, by the title queue's list type (0 direct, 1 bundle, 2 compute,
/// 3 copy): how much of the title's work comes on its compute and copy queues (a second Metal queue would let
/// compute run beside render passes; one queue today, harness gapbench7).
static BY_KIND: [[AtomicU64; 3]; 4] = [const { [const { AtomicU64::new(0) }; 3] }; 4];
static BY_KIND_AT: AtomicU64 = AtomicU64::new(0);

fn report_by_kind() {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = BY_KIND_AT.load(Ordering::Relaxed);
    if now < last + 5 || BY_KIND_AT.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let take = |k: usize, i: usize| BY_KIND[k][i].swap(0, Ordering::Relaxed);
    let (d, c, y) = ([take(0, 0), take(0, 1), take(0, 2)], [take(2, 0), take(2, 1), take(2, 2)], [take(3, 0), take(3, 1), take(3, 2)]);
    tracing::info!(
        direct_segments = d[0], direct_words = d[1], direct_waiting = d[2],
        compute_segments = c[0], compute_words = c[1], compute_waiting = c[2],
        copy_segments = y[0], copy_words = y[1], copy_waiting = y[2],
        "metal: title work by queue type (5 s)"
    );
    let borrowed_words = BORROWED_WORDS.swap(0, Ordering::Relaxed);
    let materialized_words = MATERIALIZED_WORDS.swap(0, Ordering::Relaxed);
    if borrowed_words | materialized_words != 0 {
        tracing::info!(
            borrowed_words,
            materialized_words,
            "metal: recorded submission words (5 s)"
        );
    }
}

/// Whether the phases' times are kept
/// (`VICTORY_METAL_STATS`; the write watch's takes time their steps with it).
pub(crate) fn stats_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_STATS").is_some_and(|v| v != "0"))
}

/// CPU time in [`upload_viewed`] (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
/// The last scheduled full refresh. Hold the lock until uploads have
/// entered the submit FIFO so another title queue cannot overtake them.
static REFRESHED: Mutex<Option<u64>> = Mutex::new(None);

/// The same, never reset: for a long frame's line (`VICTORY_METAL_HITCH_MS`).
static UPLOAD_ALL_NS: AtomicU64 = AtomicU64::new(0);

/// [`UPLOAD_ALL_NS`].
pub(crate) fn upload_all_ns() -> u64 {
    UPLOAD_ALL_NS.load(Ordering::Relaxed)
}

/// The CPU time spent bringing viewed textures up to date since the last call.
pub(crate) fn take_upload_ns() -> u64 {
    UPLOAD_NS.swap(0, Ordering::Relaxed)
}

/// The same sum without taking it (the slow-frame line).
pub(crate) fn upload_ns() -> u64 {
    UPLOAD_NS.load(Ordering::Relaxed)
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame, and with `VICTORY_METAL_MIDFRAME_UPLOADS=1` the viewed
/// ones the write watch saw written since the last look
/// ([`super::texture::refresh_midframe`]).
fn upload_viewed() {
    let mut refreshed = REFRESHED.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let full = *refreshed != Some(frame);
    let midframe = !full && super::texture::midframe_due();
    if !full && !midframe && !super::texture::has_untried() && !super::texture::has_noticed() && !crate::descriptor::metal::has_held()
        && !crate::descriptor::metal::has_late()
        && !crate::mips::has_ops()
    {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else if midframe {
        super::texture::refresh_midframe(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    // `VICTORY_MIPS_ON_CARD`: the mip handles' uploads, card copies and exchanges, in the order queued; the
    // slots an exchange writes again take their entries late, below.
    if crate::mips::on() {
        staging.extend(super::mipcard::drain(&mut uploads));
    }
    // `VICTORY_METAL_LATE_ENTRIES`: after the uploads, the entries of slots that waited for them.
    staging.extend(crate::descriptor::metal::take_late(&mut uploads));
    // VICTORY_METAL_VIEW_HOLD: the entries held for these uploads, copied in after them.
    let held = crate::descriptor::metal::take_held(&mut uploads);
    UPLOAD_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    UPLOAD_ALL_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if !uploads.is_empty() {
        enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
    }
    if let Some(held) = held {
        crate::descriptor::metal::held_enqueued(held, pending_token());
    }
    // VICTORY_METAL_VIEW_HOLD_ORDER: what was taken so far is in the submit queue.
    super::texture::uploads_enqueued();
    *refreshed = Some(frame);
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let pending_id = record_pending(Vec::new(), vec![(fence as usize, value)]);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// [`run_ready`]'s pump unless another thread is at it (a title polling a fence).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s);
    }
}

/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: usize, segment: Arc<Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    s.held.push(queue, Item::Segment(segment, waits));
    pump(&mut s);
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: usize) -> bool {
    state().held.holds_work(queue)
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("victory metal submit".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            let mut snapshot: Option<Arc<super::gamemv::Pair>> = None;
            loop {
                let job = {
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() {
                        q = crate::cv::wait_watched(&SUBMIT_CV, q);
                    }
                    let first = q.pop_front().unwrap();
                    // `VICTORY_METAL_LATE_ENTRIES`: `execute` enqueues its batch right after
                    // its uploads: wait for it rather than commit the uploads alone.
                    if matches!(first, SubmitJob::Uploads { .. }) && q.is_empty() && crate::descriptor::metal::late_entries() {
                        q = SUBMIT_CV.wait_timeout(q, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    // Coalesce an Uploads job with an immediately-following non-empty Batch,
                    // and coalesce back-to-back queued non-empty Batches up to 56k words so
                    // steady-state CB count stays low while an idle queue still commits immediately.
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, mut stream, staging }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, .. }) if !words.as_slice().is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, words, keep_bytes, mut owed }) = q.pop_front() else {
                                unreachable!()
                            };
                            let up = stream.sealed();
                            let words = words.as_slice();
                            let mut combined = Vec::with_capacity(up.len() + words.len());
                            combined.extend_from_slice(up);
                            combined.extend_from_slice(words);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: BatchWords::Owned(combined), keep_bytes, owed }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed } = job
                        && !words.as_slice().is_empty()
                    {
                        const MAX_MERGED_WORDS: usize = 56_000;
                        while matches!(
                            q.front(),
                            Some(SubmitJob::Batch { words: next, .. })
                                if !next.as_slice().is_empty()
                                    && words.as_slice().len() + next.as_slice().len() <= MAX_MERGED_WORDS
                        ) {
                            let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed }) =
                                q.pop_front()
                            else {
                                unreachable!()
                            };
                            *seq = (*seq).max(next_seq);
                            let words = words.make_owned();
                            words.push(super::Stream::BARRIER_WORD);
                            words.extend_from_slice(next_words.as_slice());
                            keep_bytes.extend(next_keep);
                            owed.writes.extend(next_owed.writes);
                            owed.signals.extend(next_owed.signals);
                            owed.pending_ids.extend(next_owed.pending_ids);
                            owed.segments.extend(next_owed.segments);
                            owed.snapshots.extend(next_owed.snapshots);
                            owed.pins.extend_from(next_owed.pins);
                            owed.staging.extend(next_owed.staging);
                        }
                    }
                    job
                };
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, owed } => {
                        let words = words.as_slice();
                        if words.is_empty() {
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if c.can_pay_immediately(m.completed()) {
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                pay(owed);
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        let res = m.submit_words(words);
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(bad) => {
                                if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                None
                            }
                        };
                        if let Some(pair) = owed.snapshots.last() {
                            // A failed newer dispatch also invalidates an earlier capture.
                            snapshot = serial.map(|_| pair.clone());
                        }
                        let mut owed = owed;
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        let res = m.submit(&mut stream);
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(_) => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if c.can_pay_immediately(m.completed()) {
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            crate::fence::set(fence as This, value);
                            finish_pending(&[pending_id]);
                        }
                    }
                    SubmitJob::Present { frame, size, texture, overlay } => {
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        let this_frame = snapshot.take();
                        m.present(frame, size, tex_h, ov_h, this_frame.as_ref().map_or([0; 2], |p| p.handles()));
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::FramegenBoundary(sender) => {
                        let _ = sender.send(snapshot.take());
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("victory metal completion".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.paying || c.owed.is_empty() {
                        if !held_poll() {
                            c = OWING.wait_timeout(c, IDLE_POLL).unwrap_or_else(|e| e.into_inner()).0;
                            if !c.paying && c.owed.is_empty() {
                                drop(c);
                                let mut s = state();
                                if !s.held.is_empty() {
                                    // Held work whose waits a title store may meet.
                                    pump(&mut s);
                                }
                                c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            }
                            continue;
                        }
                        let poll = if HOLDING.load(Ordering::Relaxed) { HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if !c.paying && c.owed.is_empty() && HOLDING.load(Ordering::Relaxed) {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state() {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                m.wait(next, Duration::from_millis(100));
                if complete() {
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_batch_copies_its_stream_only_when_extended() {
        let mut segment = Segment::default();
        segment.stream.copy((1, 16), (2, 32), 64);
        segment.stream.sealed();
        let segment = Arc::new(segment);
        let recorded = segment.stream.words();
        let mut words = BatchWords::Recorded(segment.clone());
        assert_eq!(words.as_slice().as_ptr(), recorded.as_ptr());

        words.make_owned().push(super::super::Stream::BARRIER_WORD);
        let (last, first) = words.as_slice().split_last().unwrap();
        assert_eq!(first, recorded);
        assert_eq!(*last, super::super::Stream::BARRIER_WORD);
        assert_ne!(first.as_ptr(), recorded.as_ptr());
    }

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn fifo_completion_waits_while_earlier_owed_entries_remain_unpaid() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 5, paying: false };
        assert!(c.can_pay_immediately(5));
        assert!(!c.can_pay_immediately(4));

        owe(&mut c.owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!c.can_pay_immediately(5));
        assert!(!c.can_pay_immediately(99));

        c.owed.pop_front();
        assert!(c.can_pay_immediately(5));
    }

    #[test]
    fn a_detached_drain_blocks_later_writes_and_immediate_signals() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 5, paying: false };
        owe(&mut c.owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(c.take_finished(4, true).is_empty());
        let first = c.take_finished(5, true);
        assert_eq!(first.len(), 1);
        assert!(c.owed.is_empty());
        assert!(!c.can_pay_immediately(5));

        // The submit worker adds a later signal while the first drain is
        // still paying. A second caller cannot take it yet.
        owe(&mut c.owed, 5, Owed { signals: vec![(1, 20)], ..Default::default() });
        assert!(c.take_finished(5, true).is_empty());
        c.paying = false;
        assert_eq!(c.take_finished(5, true)[0].signals, [(1, 20)]);
    }
}
