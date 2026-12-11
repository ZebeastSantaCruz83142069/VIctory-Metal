//! The auto-exposure adapts at the clock's rate (`VICTORY_EXPOSURE_REALTIME`,
//! off by default). Mac. Plain std, so its tests run everywhere.
//!
//! After some cuts in the opening the picture stays white for 11 to 13 s
//!. The title's exposure program (it and its step's byte:
//! `crate::title_defaults`) moves the exposure towards its target by
//! `min(dt * speed, 1)` of the gap a frame, `dt` from dword 233 (byte
//! 0x3a4) of its constant buffer b6 and `speed` from dword 236. The title
//! fills that `dt` with its timer step, which it clamps to 1/15 s; at the
//! 0.3 to 0.9 s our frames take, the eye adapts 5 to 13 times slower than
//! on the console, in real time. `VICTORY_TIME_STEP_MAX` (victory-loader)
//! lifts the clamp, but for all seven clamped timers (physics, AI,
//! animation too).
//!
//! With the switch on, that program alone reads its `dt` from a user-data
//! dword the host fills ([`victory_shader::emit::USER_FRAME_SECONDS`],
//! `emit::Options::frame_seconds_at`): the time between the last two
//! presents, clamped to [1/60 s, 1 s]. The rate clamps (dwords 234/235),
//! the snap threshold (237) and the speed (236) stay the title's. No other
//! program and no timer changes. The translation of that one program
//! differs, so the shader cache keys on it (`shader_cache`).
//!
//! `VICTORY_EXPOSURE_REALTIME=1` (or `on`): the measured frame time. A
//! number of seconds instead (`0.5`): that step every frame, for replays
//! and tests (clamped likewise). Unset, empty, `0` or `off`: off, and
//! nothing here runs.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The shortest and longest step passed, in seconds.
const STEP_MIN: f32 = 1.0 / 60.0;
const STEP_MAX: f32 = 1.0;
/// Until two presents were seen: the title's own clamped step.
const TITLE_STEP: f32 = 1.0 / 15.0;

/// What the switch says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Rule {
    Off,
    /// The time between the last two presents.
    Clock,
    /// This step, in seconds, every frame.
    Fixed(f32),
}

/// `VICTORY_EXPOSURE_REALTIME`'s rule.
pub(crate) fn rule_of(value: Option<&str>) -> Rule {
    let value = value.unwrap_or_default().trim();
    match value.to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Rule::Off,
        "1" | "on" => Rule::Clock,
        v => match v.parse::<f32>() {
            Ok(s) if s.is_finite() && s > 0.0 => Rule::Fixed(clamp_step(f64::from(s))),
            _ => Rule::Off,
        },
    }
}

/// This run's rule, read once.
pub(crate) fn rule() -> Rule {
    static RULE: OnceLock<Rule> = OnceLock::new();
    *RULE.get_or_init(|| rule_of(std::env::var("VICTORY_EXPOSURE_REALTIME").ok().as_deref()))
}

/// The byte whose dword the translation of the program with hash `hash`
/// (16 digits) reads from the host instead: only the exposure program's
/// (`crate::title_defaults::exposure`: the title profile's), only
/// with the switch on.
pub(crate) fn step_byte_for(rule: Rule, hash: &str) -> Option<u32> {
    step_byte_in(rule, hash, crate::title_defaults::exposure())
}

/// [`step_byte_for`] with the exposure program and its step byte given.
fn step_byte_in(rule: Rule, hash: &str, exposure: Option<(&str, u32)>) -> Option<u32> {
    let (program, byte) = exposure?;
    (rule != Rule::Off && hash == program).then_some(byte)
}

/// A step in seconds as passed: within [1/60, 1].
pub(crate) fn clamp_step(seconds: f64) -> f32 {
    (seconds as f32).clamp(STEP_MIN, STEP_MAX)
}

/// The step between presents at `last` and `now` (nanoseconds on one
/// clock); `None` before the first.
pub(crate) fn step_between(last: Option<u64>, now: u64) -> Option<f32> {
    last.map(|l| clamp_step(now.saturating_sub(l) as f64 / 1e9))
}

/// The last step measured, as f32 bits.
static STEP: AtomicU32 = AtomicU32::new(TITLE_STEP.to_bits());
/// The last present, nanoseconds since [`start`] plus one (0: none yet).
static LAST: AtomicU64 = AtomicU64::new(0);

fn start() -> &'static std::time::Instant {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PresentEvent {
    Title,
    MetalForward,
}

/// The clock belongs to the title's PresentX. Its Metal forwarding call is
/// a second observation of the same present, including the synchronous refit path.
pub(crate) fn presented(event: PresentEvent) {
    if rule() != Rule::Clock {
        return;
    }
    static ONCE: OnceLock<bool> = OnceLock::new();
    let once = *ONCE.get_or_init(|| std::env::var("VICTORY_METAL_EXPOSURE_ONCE").as_deref() == Ok("1"));
    sample_present(event, once, || start().elapsed().as_nanos() as u64 + 1, &LAST, &STEP);
}

fn sample_present(event: PresentEvent, once: bool, now: impl FnOnce() -> u64, last: &AtomicU64, step: &AtomicU32) {
    if once && event == PresentEvent::MetalForward {
        return;
    }
    let now = now();
    let last = last.swap(now, Ordering::Relaxed);
    if let Some(delta) = step_between((last != 0).then_some(last), now) {
        step.store(delta.to_bits(), Ordering::Relaxed);
    }
}

/// The step the program reads, as f32 bits (the user-data dword).
pub(crate) fn step_bits() -> u32 {
    match rule() {
        Rule::Fixed(s) => s.to_bits(),
        Rule::Clock => STEP.load(Ordering::Relaxed),
        Rule::Off => TITLE_STEP.to_bits(),
    }
}

/// Says what is on, once, when the host device is ready.
pub(crate) fn announce() {
    let program = match crate::title_defaults::exposure() {
        Some((program, _)) => program,
        None if rule() != Rule::Off => {
            tracing::warn!("VICTORY_EXPOSURE_REALTIME: no exposure program is known (the title profile has no [shaders] exposure): nothing changes");
            return;
        }
        None => return,
    };
    match rule() {
        Rule::Off => {}
        Rule::Clock => tracing::info!(
            "VICTORY_EXPOSURE_REALTIME=1: PS_CalculateExposure ({program}) steps by the time between presents (1/60 to 1 s), not the title's clamped step"
        ),
        Rule::Fixed(s) => tracing::info!(
            "VICTORY_EXPOSURE_REALTIME={s}: PS_CalculateExposure ({program}) steps by {s} s every frame"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" OFF "), Some("x"), Some("-1"), Some("nan")] {
            assert_eq!(rule_of(off), Rule::Off, "{off:?}");
        }
        assert_eq!(rule_of(Some("1")), Rule::Clock);
        assert_eq!(rule_of(Some("on")), Rule::Clock);
        assert_eq!(rule_of(Some("0.5")), Rule::Fixed(0.5));
        assert_eq!(rule_of(Some("5")), Rule::Fixed(1.0));
        assert_eq!(rule_of(Some("0.001")), Rule::Fixed(1.0 / 60.0));
    }

    #[test]
    fn only_the_exposure_program() {
        // Made-up hashes: the program is the given one.
        let exposure = Some(("0123456789abcdef", 0x3a4));
        assert_eq!(step_byte_in(Rule::Clock, "0123456789abcdef", exposure), Some(0x3a4));
        assert_eq!(step_byte_in(Rule::Fixed(0.5), "0123456789abcdef", exposure), Some(0x3a4));
        assert_eq!(step_byte_in(Rule::Off, "0123456789abcdef", exposure), None);
        // Another program (the reset snaps and has no step), or none given.
        assert_eq!(step_byte_in(Rule::Clock, "fedcba9876543210", exposure), None);
        assert_eq!(step_byte_in(Rule::Clock, "0123456789abcdef", None), None);
    }

    #[test]
    fn only_a_distinct_title_present_advances_the_corrected_metal_clock() {
        use PresentEvent::{MetalForward, Title};
        // The control and candidate follow the same PresentX -> Metal forward call sequence.
        for once in [false, true] {
            let last = AtomicU64::new(0);
            let step = AtomicU32::new(TITLE_STEP.to_bits());
            let send = |event, ns| sample_present(event, once, || ns, &last, &step);
            let delta = || f32::from_bits(step.load(Ordering::Relaxed));
            send(Title, 1);
            assert_eq!(delta(), TITLE_STEP);
            send(MetalForward, 1_000_001);
            assert_eq!(delta(), if once { TITLE_STEP } else { STEP_MIN });
            send(Title, 600_000_001);
            assert_eq!(delta(), if once { 0.6 } else { 0.599 });
            send(MetalForward, 601_000_001);
            assert_eq!(delta(), if once { 0.6 } else { STEP_MIN });
            // A pause retains the existing one-second upper limit.
            send(Title, 10_000_000_001);
            assert_eq!(delta(), STEP_MAX);
            send(MetalForward, 10_001_000_001);
            // A legitimate short frame immediately following the pause still counts.
            send(Title, 10_025_000_001);
            assert_eq!(delta(), if once { 0.025 } else { 0.024 });
            send(Title, 10_026_000_001);
            assert_eq!(delta(), STEP_MIN);
        }
    }

    #[test]
    fn steps() {
        assert_eq!(step_between(None, 5), None);
        assert_eq!(step_between(Some(0), 600_000_000), Some(0.6));
        // A fast frame and a stall are clamped.
        assert_eq!(step_between(Some(0), 1_000_000), Some(1.0 / 60.0));
        assert_eq!(step_between(Some(0), 4_000_000_000), Some(1.0));
        // A clock that went back gives the least step.
        assert_eq!(step_between(Some(10), 5), Some(1.0 / 60.0));
    }
}
