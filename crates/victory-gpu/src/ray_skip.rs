//! Ray passes left out while nothing builds the ray-tracing structures
//! (`VICTORY_RAY_SKIP`; mac: off by default here, see below). Plain std, so its tests run everywhere.
//!
//! The title traces its reflections and the rays of its screen probes
//! against structures that its builder (`XboxBvhBuilder.dll`) makes every
//! frame. This line holds the builder back in every frame where it cannot
//! run whole (`crate::pipeline::held_back`), and always
//! with `VICTORY_HALVES_LOCAL=1` or `VICTORY_HALVES_SHARED_LDS=1`. Then the
//! traces run against structures that were never built, and two kinds of
//! programs work on what they find:
//!
//! - The ray-tracing resolves (one program per material effect; 1,000 in
//!   the title's shader file): each
//!   shades the hits of its material, through an indirect dispatch whose
//!   records the tracing passes fill. With nothing built there is nothing
//!   to hit: in frame 1961 of an earlier run all six dispatches of one of
//!   them asked for no groups. Each one
//!   still costs a bind, an argument refresh, the argument clamp's own
//!   dispatch and its barriers.
//! - The screen probes' ray activation (one program): it chooses the rays
//!   the screen probes trace.
//!   On a host without hardware ray tracing (M1 Max) what it
//!   chooses from a structure that was never built is uninitialized voxel
//!   memory: pink and orange noise over the indoor screen probes (the
//!   prison's cell block) and glowing hair in tile-shaped blocks.
//!
//! With a part on (unset is the two above), in a frame where the builder is
//! held back, its dispatches are left out: not bound, not clamped, not run,
//! and not counted as dropped; [`log`] counts them with the frame line. In a
//! frame where the builder runs they run as before. Their pipelines are made
//! as before (the early list starts them at creation), so that the A/B runs
//! make the same pipelines and a frame the builder runs in has them.
//!
//! Programs are known by name: the bytes of the name in the shader
//! container, as `crate::ambient` knows its programs. Only compute
//! containers are searched, and only while the switch is on.
//!
//! What the picture should lose (read in the notes and the code, not seen
//! in a run):
//! - The resolves: nothing, as long as their records ask for no groups.
//!   The ambient stand-in does not replace their output: it replaces what
//!   the screen probes' temporal resolve writes and holds down what the
//!   history update writes (`crate::ambient_set`), and neither is one of
//!   those two. Their output (a 1280x720 R11G11B10 image, by the
//!   target dumps' names) is still read by the reflection passes after
//!   them (a guess from the names). If a trace does find something in an
//!   unbuilt structure, those texels keep what the image held before the
//!   resolves instead of a material's shading of a false hit.
//! - The activation: its ray choice feeds the rest of the probe chain,
//!   which ends in the screen probes' temporal resolve. With
//!   `VICTORY_AMBIENT=1` the light image that program writes is replaced
//!   whole, so that light should not change; the program's other images
//!   (it writes several) may. Without the stand-in, the title's own
//!   indirect light changes to whatever the probes hold without new rays.
//!   Leaving this program out when no rays run (seen on AMD), the picture
//!   lost light, shadows and reflections when it ran. So `activate` and `resolve` can be left out
//!   on their own.
//!
//! - The local lights' shadow rays: traced against what the structures held,
//!   they mark whole light tiles lit for a frame now and then. In the
//!   cell, on an M1 Max, the picture flashed white in radial rays and
//!   tiles 6.5 to 9.7 times per 100 frames with them, 1.6 without (all
//!   left in the opening cutscene); the ceiling lights stay.
//!
//! Unset or empty: `activate` and `shadow`, the two whose reads of a
//! structure that was never built the picture cannot keep. Every frame is
//! one where the builder is held back by default (`VICTORY_BVH_BUILDER=1`
//! is what lets it run), so this is the default that needs
//! no workaround; in a frame where the builder runs nothing is left out,
//! whichever way the switch is set.
//!
//! `VICTORY_RAY_SKIP=0` or `off`: nothing is left out, the behaviour before
//! this default (the passes run against unbuilt structures, so the noise
//! above comes back).
//!
//! `VICTORY_RAY_SKIP=1` (or `on`, `all`): the resolves and the activation
//! (the shadow rays stay on unless they are named);
//! `resolve`, `activate` or `shadow`: exactly those parts, in place of the
//! default, and parts combine with commas (`resolve,activate,shadow` is all
//! three). So `activate,shadow` is the default written out, and `shadow`
//! alone leaves the activation in. Nothing here runs but one check of a
//! stored value per container, per pipeline and per report while the
//! switch is off.
//!
//! mac: on this line unset or empty leaves nothing out ([`on_here`]: off
//! until a game run across a cut shows it). `VICTORY_RAY_SKIP=activate,shadow`
//! is the general default ([`DEFAULT`]); `0`, `off` and every named value
//! mean what they say above.

// Used by `crate::pipeline` and `crate::draw`, which are only built for
// Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The resolves of the reflection hits, one per material (a bit of what a
/// program is to this module).
pub(crate) const RESOLVE: u32 = 1 << 0;
/// The screen probes' ray activation.
pub(crate) const ACTIVATE: u32 = 1 << 1;
/// The local lights' shadow rays.
pub(crate) const SHADOW: u32 = 1 << 2;
/// `CS_ScreenProbes_TemporalResolve*` (opt-in; on Metal with
/// `VICTORY_AMBIENT=estimate` and `VICTORY_AMBIENT_LEFT == 0`, `ambient_raise`
/// still runs and overwrites `LIGHT` completely).
pub(crate) const PROBE_RESOLVE: u32 = 1 << 3;
/// Remaining `CS_ScreenProbes_*` and `CS_ScreenProbe_RayMiss` passes (opt-in;
/// excludes `ActivateRays` and `TemporalResolve`, which have their own tokens).
pub(crate) const PROBES: u32 = 1 << 4;
/// `CS_IrradianceCache_*` passes (opt-in; excludes `CS_LightMixer_*`).
pub(crate) const IRRADIANCE: u32 = 1 << 5;
/// Dead-BVH ray/shader binning and ray-budgeting passes (opt-in; preserves
/// `CS_RayPrePass_*_SSR` and counter-reset clears).
pub(crate) const RAYBINS: u32 = 1 << 6;
/// `CS_RaytraceVBuffer*` passes (opt-in; preserves `CS_RayPrePass_*_SSR`).
pub(crate) const VBUFFER: u32 = 1 << 7;
/// `CS_RTDistantShadowTrace*`, `CS_LaserLightShadowRaytracing`, and
/// `CS_CollisionRaytraced` (opt-in).
pub(crate) const DISTSHADOW: u32 = 1 << 8;
/// `CS_FinalGather*` and `CS_SpatialFilter_*` (opt-in; never matches
/// `CS_SpatialFilterAlpha`, which `VICTORY_ALPHA_LIGHT` follows).
pub(crate) const FINALGATHER: u32 = 1 << 9;
/// `CS_Primary_*` primary GI surface-cache passes (opt-in).
pub(crate) const PRIMARY: u32 = 1 << 10;
/// `CS_RTDistantShadowTrace*` and `CS_LaserLightShadowRaytracing` (opt-in;
/// excludes `CS_CollisionRaytraced`, which can stall cell loading).
pub(crate) const RTDISTSHADOW: u32 = 1 << 11;
/// `CS_ShadeAlpha` and `CS_VarianceFilterAlpha` (opt-in; for use when
/// `VICTORY_ALPHA_LIGHT=0` immediately zeroes the alpha-light volume).
pub(crate) const ALPHA_SHADE: u32 = 1 << 12;

/// Number of distinct parts tracked by this module.
const NUM_PARTS: usize = 13;
/// The parts, in the order the counts below keep them.
const PARTS: [u32; NUM_PARTS] = [
    RESOLVE,
    ACTIVATE,
    SHADOW,
    PROBE_RESOLVE,
    PROBES,
    IRRADIANCE,
    RAYBINS,
    VBUFFER,
    DISTSHADOW,
    FINALGATHER,
    PRIMARY,
    RTDISTSHADOW,
    ALPHA_SHADE,
];
/// Token names matching [`PARTS`], used in periodic extra-part log output.
const PART_TOKENS: [&str; NUM_PARTS] = [
    "resolve",
    "activate",
    "shadow",
    "probe_resolve",
    "probes",
    "irradiance",
    "raybins",
    "vbuffer",
    "distshadow",
    "finalgather",
    "primary",
    "rtdistshadow",
    "alpha_shade",
];

/// The parts left out when `VICTORY_RAY_SKIP` is unset or empty: the screen
/// probes' activation and the shadow rays, the two whose work on a
/// structure that was never built the picture cannot keep.
/// Nothing is left out in a frame where the builder runs, whatever this is.
pub(crate) const DEFAULT: u32 = ACTIVATE | SHADOW;

/// The programs' names, as their shader containers hold them (followed by
/// a part of their own and `_Wrapped`).
const NAMES: &[(u32, &[u8])] = &[
    (RESOLVE, b"CS_RaytracingResolve"),
    (ACTIVATE, b"CS_ScreenProbes_ActivateRays"),
    (SHADOW, b"CS_RaytraceShadows_Mixed"),
    (SHADOW, b"CS_TraceShadowRays"),
    (PROBE_RESOLVE, b"CS_ScreenProbes_TemporalResolve"),
    (PROBES, b"CS_ScreenProbes_ActivateProbes"),
    (PROBES, b"CS_ScreenProbes_DownsampleDepthCoordMinMaxBuffer"),
    (PROBES, b"CS_ScreenProbes_EvaluateRayRequests"),
    (PROBES, b"CS_ScreenProbes_GenerateRayBins"),
    (PROBES, b"CS_ScreenProbes_GenerateShaderBins"),
    (PROBES, b"CS_ScreenProbes_Inject"),
    (PROBES, b"CS_ScreenProbes_PrefilterRadianceMips"),
    (PROBES, b"CS_ScreenProbes_RadianceSpatialFilter"),
    (PROBES, b"CS_ScreenProbes_ResponsivenessSpatialFilter"),
    (PROBES, b"CS_ScreenProbes_TraceRays"),
    (PROBES, b"CS_ScreenProbe_RayMiss"),
    (IRRADIANCE, b"CS_IrradianceCache_"),
    (RAYBINS, b"CS_SortRayTiles"),
    (RAYBINS, b"CS_ClearRayBins"),
    (RAYBINS, b"CS_GenerateShaderBinOffsets"),
    (RAYBINS, b"CS_GenerateShaderBins_Tiled"),
    (RAYBINS, b"CS_GenerateRayBinOffsets"),
    (RAYBINS, b"CS_GenerateRayBins"),
    (RAYBINS, b"CS_GenerateRayCoords"),
    (RAYBINS, b"CS_ClassifyRayTiles"),
    (RAYBINS, b"CS_RayBudgeting"),
    (RAYBINS, b"CS_RayMiss"),
    (VBUFFER, b"CS_RaytraceVBuffer"),
    (DISTSHADOW, b"CS_RTDistantShadowTrace"),
    (DISTSHADOW, b"CS_LaserLightShadowRaytracing"),
    (DISTSHADOW, b"CS_CollisionRaytraced"),
    (RTDISTSHADOW, b"CS_RTDistantShadowTrace"),
    (RTDISTSHADOW, b"CS_LaserLightShadowRaytracing"),
    (ALPHA_SHADE, b"CS_ShadeAlpha"),
    (ALPHA_SHADE, b"CS_VarianceFilterAlpha"),
    (FINALGATHER, b"CS_FinalGather"),
    // Trailing underscore matches `CS_SpatialFilter_Std` and `CS_SpatialFilter_<hash>`
    // without ever matching `CS_SpatialFilterAlpha`.
    (FINALGATHER, b"CS_SpatialFilter_"),
    (PRIMARY, b"CS_Primary_"),
];

/// The parts `value` of `VICTORY_RAY_SKIP` turns on, and whether it was
/// understood (a value that is not understood turns nothing on).
fn parts(value: Option<&str>) -> (u32, bool) {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return (0, true);
    }
    let mut parts = 0u32;
    for part in value.split(',').map(str::trim) {
        parts |= match part.to_ascii_lowercase().as_str() {
            "1" | "on" | "all" => RESOLVE | ACTIVATE,
            "resolve" => RESOLVE,
            "activate" => ACTIVATE,
            "shadow" => SHADOW,
            "probe_resolve" => PROBE_RESOLVE,
            "probes" => PROBES,
            "irradiance" => IRRADIANCE,
            "raybins" => RAYBINS,
            "vbuffer" => VBUFFER,
            "distshadow" => DISTSHADOW,
            "rtdistshadow" => RTDISTSHADOW,
            "alpha_shade" => ALPHA_SHADE,
            "finalgather" => FINALGATHER,
            "primary" => PRIMARY,
            _ => return (0, false),
        };
    }
    (parts, true)
}

/// The parts that are on, read once (side A of `VICTORY_AB`, `crate::ab`).
///
/// Unset or empty is [`DEFAULT`] (`activate` and `shadow`), so that a run
/// on a host without hardware ray tracing needs no workaround; `0` or `off`
/// is nothing, the behaviour before that default. Any other value names its
/// parts ([`parts`]).
pub(crate) fn on() -> u32 {
    static ON: OnceLock<u32> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_RAY_SKIP").ok();
        let (on, understood) = on_here(value.as_deref());
        if !understood {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                "VICTORY_RAY_SKIP takes 0, 1, resolve, activate, shadow, probe_resolve, probes, \
                 irradiance, raybins, vbuffer, distshadow, finalgather or primary: nothing is left out"
            );
        }
        on
    })
}

/// Whether `VICTORY_AMBIENT_LEFT > 0`, meaning `ambient_raise` reads what
/// `CS_ScreenProbes_TemporalResolve` wrote into `LIGHT` and `probe_resolve`
/// must not skip it.
pub(crate) fn ambient_reads_title_light() -> bool {
    static READS: OnceLock<bool> = OnceLock::new();
    *READS.get_or_init(|| {
        let value = std::env::var("VICTORY_AMBIENT_LEFT").ok();
        crate::ambient_estimate_set::left(value.as_deref()) > 0.0
    })
}

/// mac: the parts left out on `VICTORY_AB` side `b` (`crate::ab`), the
/// recording list's: side B leaves nothing out where A leaves something,
/// else both, or `=<value>` by the rule.
pub(crate) fn parts_at(b: bool) -> u32 {
    crate::ab::value_at(
        "VICTORY_RAY_SKIP",
        b,
        on(),
        |&a| if a != 0 { 0 } else { RESOLVE | ACTIVATE },
        |v| parts(Some(v)).0,
    )
}

/// The parts either side leaves out: the programs and pipelines of those
/// are known (as [`on`] alone without a toggle of this switch).
fn learnt() -> u32 {
    on() | if crate::ab::names("VICTORY_RAY_SKIP") { parts_at(true) } else { 0 }
}

/// What `value` of `VICTORY_RAY_SKIP` leaves out, and whether it was
/// understood: unset or empty is [`DEFAULT`], any other value is its own
/// ([`parts`]).
fn effective(value: Option<&str>) -> (u32, bool) {
    if value.map(str::trim).unwrap_or_default().is_empty() {
        return (DEFAULT, true);
    }
    parts(value)
}

/// mac: [`effective`] on this line: unset or empty leaves nothing out (the
/// behaviour before upstream #763), any other value is upstream's rule, so
/// `activate,shadow` is upstream's [`DEFAULT`].
fn on_here(value: Option<&str>) -> (u32, bool) {
    if value.map(str::trim).unwrap_or_default().is_empty() {
        return (0, true);
    }
    effective(value)
}

/// The programs the parts leave out, named, joined; `None` for none.
fn what(parts: u32) -> Option<String> {
    let what: Vec<&str> = PARTS
        .into_iter()
        .filter(|p| parts & p != 0)
        .map(|p| match p {
            RESOLVE => "CS_RaytracingResolve (the shading of reflection hits, one program per material)",
            ACTIVATE => "CS_ScreenProbes_ActivateRays (the screen probes' choice of rays)",
            SHADOW => "CS_RaytraceShadows_Mixed and CS_TraceShadowRays (the local lights' shadow rays)",
            PROBE_RESOLVE => "CS_ScreenProbes_TemporalResolve (the screen probes' temporal resolve; ambient_raise still runs when VICTORY_AMBIENT=estimate and VICTORY_AMBIENT_LEFT=0)",
            PROBES => "CS_ScreenProbes_* (other screen-probe passes)",
            IRRADIANCE => "CS_IrradianceCache_* (the irradiance cache passes)",
            RAYBINS => "CS_SortRayTiles/ClearRayBins/GenerateShaderBinOffsets/RayBudgeting/RayMiss (RT ray/shader binning)",
            VBUFFER => "CS_RaytraceVBuffer (non-SSR RT V-buffer trace)",
            DISTSHADOW => "CS_RTDistantShadowTrace/LaserLightShadowRaytracing/CollisionRaytraced (RT distant/laser/collision traces)",
            RTDISTSHADOW => "CS_RTDistantShadowTrace/LaserLightShadowRaytracing (RT distant/laser shadow traces, keeping CollisionRaytraced)",
            ALPHA_SHADE => "CS_ShadeAlpha/CS_VarianceFilterAlpha (dead-BVH alpha light volume shading)",
            FINALGATHER => "CS_FinalGather and CS_SpatialFilter_* (GI final gather and std spatial filter)",
            PRIMARY => "CS_Primary_* (primary GI surface-cache passes)",
            _ => "other ray passes",
        })
        .collect();
    if what.is_empty() {
        return None;
    }
    Some(what.join(" and "))
}

/// The line said at start when something is left out.
fn start_line(parts: u32) -> Option<String> {
    what(parts).map(|what| {
        format!(
            "VICTORY_RAY_SKIP: in frames where the BVH builder is held back, dispatches of {what} \
             are left out (their pipelines are still made)"
        )
    })
}

/// The line said at start when nothing was set: the default, and the value
/// that turns it off.
fn default_line(parts: u32) -> Option<String> {
    what(parts).map(|what| {
        format!(
            "VICTORY_RAY_SKIP: by default, in frames where the BVH builder is held back, \
             dispatches of {what} are left out (their pipelines are still made); \
             VICTORY_RAY_SKIP=0 runs them"
        )
    })
}

/// Says what is left out, once, when the host device is ready.
pub(crate) fn announce() {
    let value = std::env::var("VICTORY_RAY_SKIP").ok();
    let named = !value
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .is_empty();
    let active = on();
    let line = if named {
        start_line(active)
    } else {
        default_line(active)
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
    if active & PROBE_RESOLVE != 0 && ambient_reads_title_light() {
        tracing::warn!(
            "VICTORY_RAY_SKIP=probe_resolve is disabled while VICTORY_AMBIENT_LEFT > 0 \
             (ambient_raise reads the title's LIGHT output)"
        );
    }
}

/// What the program of shader container `container` is to this module:
/// bits of [`PARTS`], 0 for nothing.
fn kind_of(container: &[u8]) -> u32 {
    NAMES
        .iter()
        .filter(|(_, name)| container.windows(name.len()).any(|w| w == *name))
        .fold(0, |kind, (k, _)| kind | k)
}

/// The programs seen so far that a part that is on leaves out, by their
/// hash as logged.
static PROGRAMS: Mutex<Option<HashMap<String, u32>>> = Mutex::new(None);

/// Programs known so far, by part ([`PARTS`]).
static KNOWN: [AtomicU64; NUM_PARTS] = [const { AtomicU64::new(0) }; NUM_PARTS];

/// The title passed the shader container `container` of `stage` for the
/// first time, `hash` as logged: remembered if a part that is on leaves
/// its program out. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    let on = learnt();
    if on == 0 || stage != "compute" {
        return;
    }
    let kind = kind_of(container) & on;
    if kind == 0 {
        return;
    }
    for (i, part) in PARTS.into_iter().enumerate() {
        if kind & part != 0 && KNOWN[i].fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                hash,
                "the first program VICTORY_RAY_SKIP leaves out while the BVH builder is held back: {}",
                name(part)
            );
        }
    }
    PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(hash.to_owned(), kind);
}

fn name(part: u32) -> &'static str {
    match part {
        RESOLVE => "CS_RaytracingResolve",
        ACTIVATE => "CS_ScreenProbes_ActivateRays",
        SHADOW => "CS_RaytraceShadows_Mixed or CS_TraceShadowRays",
        PROBE_RESOLVE => "CS_ScreenProbes_TemporalResolve",
        PROBES => "CS_ScreenProbes_*",
        IRRADIANCE => "CS_IrradianceCache_*",
        RAYBINS => "RT ray/shader binning",
        VBUFFER => "CS_RaytraceVBuffer",
        DISTSHADOW => "CS_RTDistantShadowTrace/LaserLightShadowRaytracing/CollisionRaytraced",
        RTDISTSHADOW => "CS_RTDistantShadowTrace/LaserLightShadowRaytracing",
        ALPHA_SHADE => "CS_ShadeAlpha or CS_VarianceFilterAlpha",
        FINALGATHER => "CS_FinalGather or CS_SpatialFilter_*",
        PRIMARY => "CS_Primary_*",
        _ => "other ray pass",
    }
}

/// What a title pipeline of the shaders with these hashes is to this
/// module (0: nothing, and always while the switch is off).
pub(crate) fn kind<'a>(hashes: impl Iterator<Item = &'a str>) -> u32 {
    if learnt() == 0 {
        return 0;
    }
    let programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(programs) = programs.as_ref() else {
        return 0;
    };
    hashes
        .filter_map(|hash| programs.get(hash))
        .fold(0, |kind, k| kind | k)
}

/// mac: the program name a console container holds: the word that ends in
/// `_Wrapped` (`<name>_<part>_Wrapped`), without
/// that ending.
pub(crate) fn program_name(container: &[u8]) -> Option<String> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let part = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let start = container[..at].iter().rposition(|&b| !part(b)).map_or(0, |i| i + 1);
    (start < at).then(|| String::from_utf8_lossy(&container[start..at]).into_owned())
}

/// mac: `VICTORY_PROGRAM_NAMES=1` (a diagnostic, off unless set): each
/// shader container's program name with its hash, when it is first seen, so
/// that the hashes `VICTORY_METAL_GPU_TIMES` reports can be read as passes.
pub(crate) fn log_name(stage: &str, hash: &str, container: &[u8]) {
    if !names_on() {
        return;
    }
    if let Some(name) = program_name(container) {
        tracing::info!(stage, hash, program = %name, "program first seen");
    }
}

/// mac: whether `VICTORY_PROGRAM_NAMES=1` is set (a diagnostic).
fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROGRAM_NAMES").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// mac: with `VICTORY_PROGRAM_NAMES=1`, dispatches of the programs
/// `VICTORY_RAY_SKIP` knows, run and left out, said every 2,000 of them (the
/// Metal backend has no frame line that says it).
pub(crate) fn count(kind: u8, left: bool) {
    static RAN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static LEFT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if !names_on() {
        return;
    }
    if let Some(i) = PARTS.iter().position(|p| kind & p != 0) {
        if left { &LEFT[i] } else { &RAN[i] }.fetch_add(1, Ordering::Relaxed);
    }
    if ALL.fetch_add(1, Ordering::Relaxed) % 2000 == 1999 {
        let n = |a: &[AtomicU64; 3]| a.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(ran = ?n(&RAN), left_out = ?n(&LEFT), "ray pass dispatches so far [resolve, activate, shadow]");
    }
}

/// Dispatches left out since the last [`log`], by part.
static LEFT_OUT: [AtomicU64; NUM_PARTS] = [const { AtomicU64::new(0) }; NUM_PARTS];

/// A dispatch of a pipeline of `kind` was left out: counted with its
/// first part.
pub(crate) fn left_out(kind: u32) {
    if let Some(i) = PARTS.iter().position(|p| kind & p != 0) {
        LEFT_OUT[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The line logged with the frame line, `left` dispatches left out over
/// `frames` frames and `known` programs seen, by part.
fn frame_line(left: [u64; NUM_PARTS], frames: f64, known: [u64; NUM_PARTS]) -> String {
    let denom = frames.max(1.0);
    let resolve = left[0] as f64 / denom;
    let activate = left[1] as f64 / denom;
    let shadow = left[2] as f64 / denom;
    let mut line = format!(
        "ray passes left out while the BVH builder is held back (VICTORY_RAY_SKIP): \
         {resolve:.1} CS_RaytracingResolve, {activate:.1} CS_ScreenProbes_ActivateRays and \
         {shadow:.1} shadow-ray dispatches/frame; programs known {}, {} and {}",
        known[0], known[1], known[2]
    );
    let mut extra = Vec::new();
    for i in 3..NUM_PARTS {
        if left[i] > 0 || known[i] > 0 {
            extra.push(format!("{}={:.1}({})", PART_TOKENS[i], left[i] as f64 / denom, known[i]));
        }
    }
    if !extra.is_empty() {
        line.push_str("; extra: ");
        line.push_str(&extra.join(", "));
    }
    line
}

/// With the frame line, over `frames` frames: the dispatches left out.
/// Nothing while the switch is off.
pub(crate) fn log(frames: f64) {
    if learnt() == 0 {
        return;
    }
    let left = LEFT_OUT.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let known = KNOWN.each_ref().map(|n| n.load(Ordering::Relaxed));
    tracing::info!("{}", frame_line(left, frames, known));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// mac: a container's program name is the word before `_Wrapped`.
    #[test]
    fn a_program_is_named_by_the_word_before_wrapped() {
        let c = b"\0\x01junk\0CS_ScreenProbes_ActivateRays_39f0e9ae_Wrapped\0more";
        assert_eq!(program_name(c).as_deref(), Some("CS_ScreenProbes_ActivateRays_39f0e9ae"));
        assert_eq!(program_name(b"no name here"), None);
        assert_eq!(program_name(b"\0_Wrapped"), None);
    }

    /// mac: `VICTORY_AB` (`crate::ab`): side B leaves out both parts where
    /// side A leaves out none, or the parts given, and the programs of what
    /// either side leaves out are learnt.
    #[test]
    fn side_b_leaves_out_the_other_parts_and_both_sides_are_learnt() {
        // Only where side A leaves nothing out.
        if on() != 0 {
            return;
        }
        assert_eq!((parts_at(false), parts_at(true), learnt()), (0, 0, 0), "no toggle: nothing, as before");
        let with = |toggle: &str, f: &dyn Fn()| {
            crate::ab::force(Some(crate::ab::parse(toggle).unwrap()), false);
            f();
            crate::ab::force(None, false);
        };
        with("VICTORY_RAY_SKIP:10", &|| {
            assert_eq!((parts_at(false), parts_at(true)), (0, RESOLVE | ACTIVATE));
            assert_eq!(learnt(), RESOLVE | ACTIVATE);
        });
        with("VICTORY_RAY_SKIP=activate:10", &|| assert_eq!((parts_at(true), learnt()), (ACTIVATE, ACTIVATE)));
        with("VICTORY_RAY_SKIP=probes,irradiance:10", &|| {
            assert_eq!((parts_at(true), learnt()), (PROBES | IRRADIANCE, PROBES | IRRADIANCE));
        });
        with("VICTORY_DIRTY_ROWS:10", &|| assert_eq!((parts_at(true), learnt()), (0, 0), "another switch"));
    }

    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parts(None), (0, true));
        assert_eq!(parts(Some("")), (0, true));
        assert_eq!(parts(Some(" 0 ")), (0, true));
        assert_eq!(parts(Some("OFF")), (0, true));
        assert_eq!(parts(Some("1")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("on")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("all")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("resolve")), (RESOLVE, true));
        assert_eq!(parts(Some(" Activate ")), (ACTIVATE, true));
        assert_eq!(parts(Some("resolve, activate")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("shadow")), (SHADOW, true));
        assert_eq!(parts(Some("1,shadow")), (RESOLVE | ACTIVATE | SHADOW, true));
        // Opt-in granular dead-BVH tokens.
        assert_eq!(parts(Some("probe_resolve")), (PROBE_RESOLVE, true));
        assert_eq!(parts(Some("probes")), (PROBES, true));
        assert_eq!(parts(Some("irradiance")), (IRRADIANCE, true));
        assert_eq!(parts(Some("raybins")), (RAYBINS, true));
        assert_eq!(parts(Some("vbuffer")), (VBUFFER, true));
        assert_eq!(parts(Some("distshadow")), (DISTSHADOW, true));
        assert_eq!(parts(Some("finalgather")), (FINALGATHER, true));
        assert_eq!(parts(Some("primary")), (PRIMARY, true));
        assert_eq!(
            parts(Some("resolve,activate,shadow,probe_resolve,probes,irradiance,raybins,vbuffer,distshadow,finalgather,primary")),
            (
                RESOLVE
                    | ACTIVATE
                    | SHADOW
                    | PROBE_RESOLVE
                    | PROBES
                    | IRRADIANCE
                    | RAYBINS
                    | VBUFFER
                    | DISTSHADOW
                    | FINALGATHER
                    | PRIMARY,
                true
            )
        );
        assert_eq!(parts(Some("yes")), (0, false));
        assert_eq!(parts(Some("resolve,x")), (0, false));
    }

    /// Unset or empty is the default: the activation and the shadow rays,
    /// so that a host without hardware ray tracing needs no workaround.
    /// `0` and `off` name nothing, so the passes run as they did before.
    #[test]
    fn unset_is_the_activation_and_the_shadow_rays() {
        assert_eq!(effective(None), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("")), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("   ")), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("0")), (0, true));
        assert_eq!(effective(Some(" off ")), (0, true));
        // A named value is exactly its parts, in place of the default.
        assert_eq!(effective(Some("activate")), (ACTIVATE, true));
        assert_eq!(effective(Some("activate,shadow")), (DEFAULT, true));
        assert_eq!(effective(Some("resolve")), (RESOLVE, true));
        assert_eq!(effective(Some("probes,irradiance")), (PROBES | IRRADIANCE, true));
        assert_eq!(effective(Some("yes")), (0, false));
    }

    /// mac: unset or empty leaves nothing out here; the named values are
    /// the general ones, and `activate,shadow` turns the default on.
    #[test]
    fn unset_leaves_nothing_out_on_this_line() {
        assert_eq!(on_here(None), (0, true));
        assert_eq!(on_here(Some("")), (0, true));
        assert_eq!(on_here(Some("  ")), (0, true));
        assert_eq!(on_here(Some("0")), (0, true));
        assert_eq!(on_here(Some("off")), (0, true));
        assert_eq!(on_here(Some("activate,shadow")), (DEFAULT, true));
        assert_eq!(on_here(Some(" shadow , activate ")), (DEFAULT, true));
        assert_eq!(on_here(Some("1")), (RESOLVE | ACTIVATE, true));
        assert_eq!(on_here(Some("shadow")), (SHADOW, true));
        assert_eq!(on_here(Some("probes,raybins")), (PROBES | RAYBINS, true));
        assert_eq!(on_here(Some("yes")), (0, false));
        // Unset: no start line (`announce` says nothing, as before).
        assert_eq!(default_line(on_here(None).0), None);
    }

    /// The default line names its parts and the value that runs them.
    #[test]
    fn the_default_line_says_how_to_turn_it_off() {
        let line = default_line(DEFAULT).unwrap();
        assert!(line.starts_with("VICTORY_RAY_SKIP: "), "{line}");
        assert!(
            line.contains("by default") && line.contains("ActivateRays"),
            "{line}"
        );
        assert!(
            line.contains("shadow rays") && line.contains("VICTORY_RAY_SKIP=0"),
            "{line}"
        );
        assert_eq!(default_line(0), None);
    }

    /// Programs are known by their name anywhere in the container, as the
    /// title's shader file names them; others (including real SSR and alpha
    /// lighting) are never matched.
    #[test]
    fn programs_are_known_by_name() {
        let container = |name: &str| {
            let mut c = vec![0u8; 300];
            c.extend_from_slice(name.as_bytes());
            c.extend_from_slice(b"_Wrapped\0\x01\x02");
            c
        };
        assert_eq!(kind_of(&container("CS_RaytracingResolve_a56bfb9c")), RESOLVE);
        assert_eq!(kind_of(&container("CS_ScreenProbes_ActivateRays_d60186e6")), ACTIVATE);
        assert_eq!(kind_of(&container("CS_RaytraceShadows_Mixed_22f3acbc")), SHADOW);
        assert_eq!(kind_of(&container("CS_TraceShadowRays_Checkerboard_c568be8a")), SHADOW);
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c")),
            PROBE_RESOLVE
        );
        assert_eq!(kind_of(&container("CS_ScreenProbes_ActivateProbes_9083c094")), PROBES);
        assert_eq!(kind_of(&container("CS_ScreenProbes_GenerateShaderBins_f54cc70b")), PROBES);
        assert_eq!(kind_of(&container("CS_ScreenProbes_TraceRays_RayBinning_BVH")), PROBES);
        assert_eq!(kind_of(&container("CS_ScreenProbe_RayMiss_80a88544")), PROBES);
        assert_eq!(kind_of(&container("CS_IrradianceCache_GenerateShadowTraceArgs_17b68bb5")), IRRADIANCE);
        assert_eq!(kind_of(&container("CS_IrradianceCache_Shade_823aad37")), IRRADIANCE);
        assert_eq!(kind_of(&container("CS_SortRayTiles_663796eb")), RAYBINS);
        assert_eq!(kind_of(&container("CS_ClearRayBins_3eb23950")), RAYBINS);
        assert_eq!(kind_of(&container("CS_GenerateShaderBinOffsets_84edd24c")), RAYBINS);
        assert_eq!(kind_of(&container("CS_RayBudgeting_Cull_RayBinning_7e56ad0f")), RAYBINS);
        assert_eq!(kind_of(&container("CS_RayMiss_de6b91a6")), RAYBINS);
        assert_eq!(kind_of(&container("CS_RaytraceVBuffer")), VBUFFER);
        assert_eq!(kind_of(&container("CS_RTDistantShadowTrace32_Tiled")), DISTSHADOW | RTDISTSHADOW);
        assert_eq!(kind_of(&container("CS_LaserLightShadowRaytracing_c3ab3042")), DISTSHADOW | RTDISTSHADOW);
        assert_eq!(kind_of(&container("CS_CollisionRaytraced_2776e795")), DISTSHADOW);
        assert_eq!(kind_of(&container("CS_ShadeAlpha_68a7b5b7")), ALPHA_SHADE);
        assert_eq!(kind_of(&container("CS_VarianceFilterAlpha_b92710bc")), ALPHA_SHADE);
        assert_eq!(kind_of(&container("CS_FinalGather_0_1_1_0_a1d0fa7d")), FINALGATHER);
        assert_eq!(kind_of(&container("CS_SpatialFilter_Std_be0b86ce")), FINALGATHER);
        assert_eq!(kind_of(&container("CS_SpatialFilter_be0b86ce")), FINALGATHER);
        assert_eq!(kind_of(&container("CS_Primary_RegisterAllocationRequests_98f31ccb")), PRIMARY);

        // None of the new opt-in groups are matched by the original 3 bits.
        let legacy = RESOLVE | ACTIVATE | SHADOW;
        for name in [
            "CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c",
            "CS_ScreenProbes_ActivateProbes_9083c094",
            "CS_ScreenProbes_TraceRays_RayBinning_BVH",
            "CS_IrradianceCache_Shade_823aad37",
            "CS_SortRayTiles_663796eb",
            "CS_RaytraceVBuffer",
            "CS_RTDistantShadowTrace32_Tiled",
            "CS_FinalGather_0_1_1_0_a1d0fa7d",
            "CS_Primary_Shade_e186f854",
        ] {
            assert_eq!(kind_of(&container(name)) & legacy, 0, "{name}");
        }

        // Real SSR, mirror/water, LightMixer, counter resets, shadow masks, and
        // alpha lighting MUST NEVER be matched by any group.
        for preserved in [
            "CS_RayPrePass_Opaque_SSR_a80bdf75",
            "CS_RayPrePass_Water_SSR_5f27049d",
            "CS_RayPrePass_Alpha_a80bdf75",
            "CS_ResolveToMirrorGBuffer_6e781040",
            "CS_SpatialFilterAlpha_08e7839f",
            "CS_LightMixer_SampleIrradianceCache_72e643bc",
            "CS_LightMixer_ActivateIrradianceCache_cf48a295",
            "CS_GenerateShadowMasks_HairOnly_13d14336",
            "CS_GenerateShadowMasks_Checkerboard_NoHair_5e982407",
            "CS_ClearRayCounts_ed163eaa",
            "CS_ClearShaderBins_6dd69c54",
            "CS_ResetRayTileArgs_8bf84da7",
            "CS_CollisionDepthBased_4232c537",
            "CS_RTDistantShadowCopyDepthHalfRes_939a81a3",
            "CS_RTDistantShadowFinalUpsample_588514d8",
            "CS_RaytracingResolv",
        ] {
            assert_eq!(kind_of(&container(preserved)), 0, "{preserved} must never be matched");
        }
        assert_eq!(kind_of(b""), 0);
    }

    /// Nothing left out is a program the ambient stand-in follows (except
    /// `probe_resolve`, which explicitly targets `CS_ScreenProbes_TemporalResolve`
    /// while Metal still runs `ambient_raise`), and none of the other ambient
    /// or `VICTORY_ALPHA_LIGHT` programs is ever matched.
    #[test]
    fn the_ambient_stand_ins_programs_are_never_left_out() {
        use crate::ambient_set::{PROGRAM, REFLECTED, RESOLVES, SKY, role_of};
        for &(part, name) in NAMES {
            if part == PROBE_RESOLVE {
                assert_eq!(role_of(name), RESOLVES, "{}", String::from_utf8_lossy(name));
            } else {
                assert_eq!(role_of(name), 0, "{}", String::from_utf8_lossy(name));
            }
        }
        assert_eq!(kind_of(PROGRAM), PROBE_RESOLVE);
        assert_eq!(kind_of(PROGRAM) & (DEFAULT | RESOLVE | ACTIVATE | SHADOW), 0);
        for name in [REFLECTED, SKY] {
            assert_eq!(kind_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
        // Nor one the estimate follows (`VICTORY_AMBIENT=estimate`).
        use crate::ambient_estimate_set as estimate;
        for &(_, name) in NAMES {
            assert_eq!(estimate::role_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
        for name in [estimate::RADIANCE_PROGRAM, estimate::AIR_PROGRAM] {
            assert_eq!(kind_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
        // Nor `VICTORY_ALPHA_LIGHT`'s program (`CS_SpatialFilterAlpha`).
        assert_eq!(kind_of(crate::alpha_light_set::PROGRAM), 0);
    }

    #[test]
    fn the_lines_say_what_is_left_out() {
        assert_eq!(start_line(0), None);
        let both = start_line(RESOLVE | ACTIVATE).unwrap();
        assert!(
            both.starts_with("VICTORY_RAY_SKIP: ")
                && both.contains("CS_RaytracingResolve")
                && both.contains("ActivateRays"),
            "{both}"
        );
        assert!(!start_line(RESOLVE).unwrap().contains("ActivateRays"));
        assert!(!start_line(ACTIVATE).unwrap().contains("RaytracingResolve"));
        let shadow = start_line(SHADOW).unwrap();
        assert!(shadow.contains("shadow rays") && !shadow.contains("Resolve"), "{shadow}");
        let extra_start = start_line(PROBES | IRRADIANCE | PROBE_RESOLVE).unwrap();
        assert!(
            extra_start.contains("TemporalResolve")
                && extra_start.contains("CS_ScreenProbes_*")
                && extra_start.contains("CS_IrradianceCache_*"),
            "{extra_start}"
        );

        let mut left = [0u64; NUM_PARTS];
        let mut known = [0u64; NUM_PARTS];
        left[0] = 3_160;
        left[1] = 10;
        left[2] = 25;
        known[0] = 278;
        known[1] = 1;
        known[2] = 2;
        let line = frame_line(left, 10.0, known);
        assert!(
            line.contains(" 316.0 CS_RaytracingResolve, 1.0 CS_ScreenProbes_ActivateRays and 2.5 shadow-ray dispatches/frame; programs known 278, 1 and 2"),
            "{line}"
        );
        assert!(!line.contains("; extra:"), "{line}");

        left[4] = 120; // probes
        known[4] = 11;
        left[5] = 200; // irradiance
        known[5] = 27;
        let line_extra = frame_line(left, 10.0, known);
        assert!(
            line_extra.contains("; extra: probes=12.0(11), irradiance=20.0(27)"),
            "{line_extra}"
        );
    }
}
