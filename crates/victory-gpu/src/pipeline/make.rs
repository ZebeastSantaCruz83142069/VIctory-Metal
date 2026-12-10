//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and Grand
//! Theft Auto VI's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! The title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Passes over the screen have workers and a longer wait of their own (see
//! [`screen`]): the title fills its lighting tables
//! with such draws once, at the world's first frame.
//! With the title watchdog disabled, Metal compute dispatches have a separate
//! per-pipeline deadline because a lost initialization dispatch can affect
//! every later frame.
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::screen;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    /// The first title frame a use waited for it (`VICTORY_LIVE_BUDGET`); `u64::MAX` before.
    first_wait_frame: AtomicU64,
    /// Whether a regular Metal graphics wait already timed out (`VICTORY_METAL_PIPELINE_RETRY_MS`).
    graphics_retry: GraphicsRetry,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`VICTORY_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    compute_wait_expired: AtomicBool,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `VICTORY_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// mac (`VICTORY_SHADER_AB`): a twin's pipeline, whose graphics state is
    /// this one's (the state owns pointers into itself, so it is not copied).
    graphics_of: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
            graphics_retry: GraphicsRetry::default(),
            made,
            metal: OnceLock::new(),
            compute_wait_expired: AtomicBool::new(false),
            skipped_shader,
            used: AtomicBool::new(false),
            graphics_of: None,
        }
    }

    /// mac (`VICTORY_SHADER_AB`, `crate::shader_ab`): `a`'s twin, made from
    /// `shaders` (each `a` shader's side-B twin) with `a`'s graphics state.
    pub(crate) fn twin(shaders: Vec<Arc<Shader>>, a: &Arc<Pending>) -> Pending {
        let made = OnceLock::new();
        if a.skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: a.screen,
            key: format!("{}#b", a.key),
            shaders,
            graphics: None,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
            graphics_retry: GraphicsRetry::default(),
            made,
            metal: OnceLock::new(),
            compute_wait_expired: AtomicBool::new(false),
            skipped_shader: a.skipped_shader.clone(),
            used: AtomicBool::new(false),
            graphics_of: Some(a.clone()),
        }
    }

    /// Its graphics state, or its original's (a twin's).
    fn graphics(&self) -> Option<&GraphicsState> {
        self.graphics.as_deref().or_else(|| self.graphics_of.as_ref().and_then(|a| a.graphics.as_deref()))
    }

    fn note_use(&self) {
        // A first use schedules an early start next time even if the pipeline isn't made this time.
        if !self.used.swap(true, Ordering::Relaxed) {
            super::library::note_used(&self.key);
            #[cfg(feature = "diagnostics")]
            log("used", &self.key, String::new);
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                if crate::stream_times::on() {
                    crate::stream_times::made(started.elapsed().as_micros() as u64);
                }
                let _ = self.metal.set(made);
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `VICTORY_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads, unless
/// `VICTORY_PIPELINE_WAIT_MS` shortens it.
const BUDGET: Duration = Duration::from_millis(500);

/// mac: [`BUDGET`], or `VICTORY_PIPELINE_WAIT_MS=<ms>` below it. A pipeline
/// first used in play then drops its draws for a few frames instead of
/// holding the frame for up to half a second (screen passes and the compute
/// pipelines of watchdog-off runs keep their own, longer waits).
fn budget() -> Duration {
    static SET: OnceLock<Duration> = OnceLock::new();
    *SET.get_or_init(|| budget_from(std::env::var("VICTORY_PIPELINE_WAIT_MS").ok().as_deref()))
}

/// The wait a value of the variable stands for (whole milliseconds, at most
/// [`BUDGET`]; anything else is [`BUDGET`]).
fn budget_from(value: Option<&str>) -> Duration {
    parse_wait_ms(value).unwrap_or(BUDGET)
}

fn parse_wait_ms(value: Option<&str>) -> Option<Duration> {
    value
        .and_then(|v| v.trim().parse().ok())
        .map(|ms| Duration::from_millis(ms).min(BUDGET))
}

/// `VICTORY_METAL_PIPELINE_RETRY_MS=<ms>` (off by default): from title frame
/// 300, after an ordinary Metal graphics wait times out, a later use of that
/// pipeline has at most this much of the frame's budget. A zero cap polls for readiness.
fn metal_graphics_retry_budget() -> Option<Duration> {
    static RETRY: OnceLock<Option<Duration>> = OnceLock::new();
    *RETRY.get_or_init(|| {
        parse_wait_ms(
            std::env::var("VICTORY_METAL_PIPELINE_RETRY_MS")
                .ok()
                .as_deref(),
        )
    })
}

#[derive(Default)]
struct GraphicsRetry {
    timed_out: AtomicBool,
}

impl GraphicsRetry {
    fn limit(&self, budget: Duration, cap: Option<Duration>) -> Duration {
        match cap {
            Some(cap) if self.timed_out.load(Ordering::Relaxed) => budget.min(cap),
            _ => budget,
        }
    }

    /// A wait with only the retry allowance left does not use up this pipeline's initial wait.
    fn record_timeout(&self, left: Duration, cap: Option<Duration>) -> bool {
        cap.is_some_and(|cap| left > cap && !self.timed_out.swap(true, Ordering::Relaxed))
    }
}

/// `VICTORY_LIVE_BUDGET=1`: once the title is past its first 300 frames, a
/// use waits for a pipeline that is still being made by these budgets instead of [`BUDGET`]'s half second, and
/// is skipped for that frame past them (the frame line's `skipped`). A pipeline's first waited frame, with at
/// most [`BURST_QUEUE`] pipelines queued, waits longer, so one new pipeline or a few are there within the frame;
/// a burst of them, or a slow one's later frames, wait only the short time, and the workers make them behind the
/// frames. `VICTORY_GRAPHICS_BUDGET_MS` and `VICTORY_COMPUTE_BUDGET_MS` give the time outright (and turn this on).
const GRAPHICS_QUIET_MS: u64 = 80;
const COMPUTE_QUIET_MS: u64 = 100;
const GRAPHICS_BURST_MS: u64 = 12;
const COMPUTE_BURST_MS: u64 = 20;
const BURST_QUEUE: u64 = 8;
const LIVE_BUDGET_START_FRAME: u64 = 300;

fn live_budget_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LIVE_BUDGET"))
}

/// `VICTORY_GRAPHICS_BUDGET_MS`: the wait for a graphics pipeline past the first 300 frames.
fn graphics_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_GRAPHICS_BUDGET_MS").ok().and_then(|s| s.trim().parse::<u64>().ok()))
}

/// `VICTORY_COMPUTE_BUDGET_MS`: the same for a compute pipeline.
fn compute_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_COMPUTE_BUDGET_MS").ok().and_then(|s| s.trim().parse::<u64>().ok()))
}

/// A frame's wait budget for a pipeline that is no screen pass.
fn live_budget(on: bool, graphics: bool, frame: u64, first_frame: bool, waiting: u64, override_ms: Option<u64>) -> Duration {
    if frame < LIVE_BUDGET_START_FRAME || !(on || override_ms.is_some()) {
        return BUDGET;
    }
    if let Some(ms) = override_ms {
        return Duration::from_millis(ms);
    }
    let ms = if first_frame && waiting <= BURST_QUEUE {
        if graphics { GRAPHICS_QUIET_MS } else { COMPUTE_QUIET_MS }
    } else if graphics {
        GRAPHICS_BURST_MS
    } else {
        COMPUTE_BURST_MS
    };
    Duration::from_millis(ms)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines made so far this run (the FPS counter's shader rows).
static MADE: AtomicU64 = AtomicU64::new(0);

/// Pipelines made so far this run, for the FPS counter.
pub(crate) fn made_so_far() -> u64 {
    MADE.load(Ordering::Relaxed)
}

/// Uses skipped because the pipeline was still being made when the frame's wait budget ran out.
static PENDING_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Such skips since the last call (for the frame summary).
pub(crate) fn take_pending_skips() -> u64 {
    PENDING_SKIPS.swap(0, Ordering::Relaxed)
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    p.note_use();
    if p.made.get().is_none() {
        start(p, true);
        wait(p, crate::frame::current(), false);
        if p.made.get().is_none() {
            PENDING_SKIPS.fetch_add(1, Ordering::Relaxed);
        }
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`VICTORY_GPU=metal`), queued on first use.
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    p.note_use();
    if p.made.get().is_none() {
        start(p, true);
        static WATCHDOG_DISABLED: OnceLock<bool> = OnceLock::new();
        let is_compute = p.graphics().is_none() && p.shaders.first().is_some_and(|shader| shader.stage == "compute");
        if is_compute && *WATCHDOG_DISABLED.get_or_init(|| {
            std::env::var_os("VICTORY_NO_HANG_WATCHDOG").is_some_and(|v| v != "0")
        }) {
            wait_compute(p);
        } else {
            wait(p, crate::frame::current(), true);
        }
    }
    let metal = p.metal.get();
    if metal.is_none() && p.made.get().is_none() && crate::stream_times::on() {
        crate::stream_times::pending_pipeline_lookup();
    }
    metal?.as_ref()
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::Relaxed);
    if first {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if p.made.get().is_none() && !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, false);
    }
}

/// mac (`VICTORY_SHADER_AB`): starts twin `b` along with its original `a`
/// if [`early`] started `a` (the twin of a pipeline first used later starts
/// at that use, `super::metal_pipeline_side`).
pub(crate) fn early_twin(b: &Arc<Pending>, a: &Pending) {
    if a.queued.load(Ordering::Relaxed) && b.made.get().is_none() && !b.shaders.is_empty() {
        start(b, false);
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64, metal: bool) {
    if p.screen && wait_long(p) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let first_frame = match p.first_wait_frame.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => true,
        Err(prev) => prev == frame,
    };
    let graphics = p.graphics().is_some();
    let override_ms = if graphics { graphics_budget_override() } else { compute_budget_override() };
    let live = live_budget(live_budget_on(), graphics, frame, first_frame, WAITING.load(Ordering::Relaxed), override_ms);
    // `VICTORY_PIPELINE_WAIT_MS` still bounds the wait, unless one of the explicit budgets is in force.
    let allowed = if override_ms.is_some() && frame >= LIVE_BUDGET_START_FRAME {
        live
    } else {
        live.min(budget())
    };
    let retry = if metal && graphics && !p.screen && frame >= LIVE_BUDGET_START_FRAME {
        metal_graphics_retry_budget()
    } else {
        None
    };
    let allowed = p.graphics_retry.limit(allowed, retry);
    let left = allowed.saturating_sub(Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    let (elapsed, made) = wait_until_made(p, left);
    let waited = elapsed.as_micros() as u64;
    WAITED_US.fetch_add(waited, Ordering::Relaxed);
    if crate::stream_times::on() {
        crate::stream_times::waited(waited, !made);
    }
    if !made && p.graphics_retry.record_timeout(left, retry) {
        tracing::info!(
            frame,
            shaders = ?p.shaders,
            waited_ms = elapsed.as_millis() as u64,
            "Metal graphics pipeline timed out: later waits use the retry cap"
        );
    }
}

fn wait_compute(p: &Pending) {
    if p.compute_wait_expired.load(Ordering::Relaxed) {
        return;
    }
    let (elapsed, made) = wait_until_made(p, Duration::from_secs(10));
    let waited_ms = elapsed.as_millis() as u64;
    if crate::stream_times::on() {
        crate::stream_times::waited(elapsed.as_micros() as u64, !made);
    }
    if !made && !p.compute_wait_expired.swap(true, Ordering::Relaxed) {
        tracing::warn!(shaders = ?p.shaders, waited_ms, "Metal compute dispatch dropped while pipeline was still compiling");
    } else if made && elapsed >= BUDGET {
        tracing::info!(shaders = ?p.shaders, waited_ms, "waited for a cold Metal compute pipeline");
    }
}

fn wait_until_made(p: &Pending, budget: Duration) -> (Duration, bool) {
    if budget.is_zero() {
        return (Duration::ZERO, p.made.get().is_some());
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let _held = done
        .wait_timeout_while(held, budget, |_| p.made.get().is_none())
        .unwrap_or_else(|e| e.into_inner());
    let elapsed = started.elapsed();
    crate::stream_times::add_waited_total(elapsed.as_micros() as u64);
    (elapsed, p.made.get().is_some())
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let (elapsed, made) = wait_until_made(p, left);
    if !made {
        screen::ran_out();
    }
    let ms = elapsed.as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            let max_workers = if crate::metal::on() { 12 } else { 8 };
            std::thread::available_parallelism().map_or(2, |n| (n.get() * 2 / 3).clamp(2, max_workers))
        };
        let name = if p.screen { "victory-pipelines-screen" } else { "victory-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            MADE.fetch_add(1, Ordering::Relaxed);
            WAITING.fetch_sub(1, Ordering::Relaxed);
            if p.screen {
                screen::made();
            }
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)].push_back(p);
    work.notify_one();
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if kind == 0 || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry
        }
        p.make();
        MADE.fetch_add(1, Ordering::Relaxed);
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_retry_cap_applies_only_after_a_longer_wait_times_out() {
        let retry = GraphicsRetry::default();
        let twelve_ms = Duration::from_millis(12);
        let cap = Some(twelve_ms);
        assert_eq!(parse_wait_ms(None), None);
        assert_eq!(parse_wait_ms(Some("invalid")), None);
        assert_eq!(parse_wait_ms(Some("0")), Some(Duration::ZERO));
        assert_eq!(parse_wait_ms(Some("12")), cap);
        assert_eq!(parse_wait_ms(Some("501")), Some(BUDGET));
        assert!(!retry.record_timeout(BUDGET, None));
        assert!(!retry.record_timeout(twelve_ms, cap));
        assert_eq!(retry.limit(BUDGET, cap), BUDGET);

        assert!(retry.record_timeout(BUDGET, cap));
        assert!(!retry.record_timeout(BUDGET, cap));
        assert_eq!(retry.limit(BUDGET, cap), twelve_ms);
        let five_ms = Duration::from_millis(5);
        assert_eq!(retry.limit(five_ms, cap), five_ms);
        assert_eq!(retry.limit(BUDGET, Some(Duration::ZERO)), Duration::ZERO);
        assert_eq!(retry.limit(BUDGET, None), BUDGET);
        assert_eq!(GraphicsRetry::default().limit(BUDGET, cap), BUDGET);
    }

    #[test]
    fn compute_wait_does_not_treat_a_refused_pipeline_as_pending() {
        let pending = Pending::new(Vec::new(), None, &[]);
        assert!(!wait_until_made(&pending, Duration::ZERO).1);
        assert!(pending.made.set(None).is_ok());
        assert!(wait_until_made(&pending, Duration::ZERO).1);
        wait_compute(&pending);
        assert!(!pending.compute_wait_expired.load(Ordering::Relaxed));
    }

    /// `VICTORY_LIVE_BUDGET`: off, half a second always; on, the first 300 frames keep it,
    /// a quiet first use waits longer than a burst or a slow pipeline's later frames, and an override is taken as given.
    #[test]
    fn adaptive_live_budget_waits_longer_on_quiet_first_use_and_drops_on_bursts_or_repeats() {
        assert_eq!(live_budget(false, true, 500, true, 1, None), BUDGET);
        assert_eq!(live_budget(true, true, 100, true, 1, None), BUDGET);
        assert_eq!(live_budget(true, false, 299, false, 50, Some(0)), BUDGET);
        assert_eq!(live_budget(false, true, 500, true, 1, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, true, 500, false, 50, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, false, 500, true, 1, Some(0)), Duration::ZERO);
        assert_eq!(live_budget(true, true, 500, true, 1, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, true, 500, true, BURST_QUEUE, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, false, 500, true, BURST_QUEUE, None), Duration::from_millis(COMPUTE_QUIET_MS));
        assert_eq!(live_budget(true, true, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(true, false, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(COMPUTE_BURST_MS));
        assert_eq!(live_budget(true, true, 501, false, 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(true, false, 501, false, 1, None), Duration::from_millis(COMPUTE_BURST_MS));
    }

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }
}
