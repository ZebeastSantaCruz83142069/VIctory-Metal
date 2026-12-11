//! mac: translation switches compared within one run (`VICTORY_SHADER_AB`, `VICTORY_GPU=metal`).
//!
//! `VICTORY_AB` (`crate::ab`) flips a runtime switch every few seconds so that one run measures both sides of it in
//! the same scene; it refuses switches that change shader translation, since a pipeline is made once. Separate runs
//! of one setting differ by up to 13 % in the cell (harness ASTRA-LOG, 2 December), so a translation switch worth a
//! few percent cannot be judged from separate runs. With `VICTORY_SHADER_AB=<changes>` every title pipeline gets a
//! twin made from translations with this run's options changed as `<changes>` says (side B; side A is this run's
//! options as the environment sets them, including any per-program overrides), and a list records with the twins
//! while its `VICTORY_AB` side is B. Set
//! `VICTORY_AB=none:<seconds>` to flip the side (`none` changes nothing else); the frame lines name each frame's side
//! as with any `VICTORY_AB` run (harness `vm-ab2.py`).
//!
//! `ATOMIC_UMAX` compares the per-wave 64-bit maximum reduction.
//! `HALVES_GROUP_SKIP` compares the opened-skip lowering while keeping the rest of the half-wave settings fixed.
//! `<changes>`: names separated by commas, each turning a translation switch on, or off with a leading `-`:
//! `LEGACY_FCMP`, `GROUP_FENCE`, `LOOSE_MINMAX`, `LOOSE_MED3`, `SHADER_CLEAN` (every clean-up pass), `FAST_MATH`,
//! `FAST_FLUSH`, `HALVES_FAST_FIRST`, `NATIVE_F16`, `F16_HOST`, `F16_LEAN`, `READ_BLOCKS=<n>` (`-READ_BLOCKS` for none),
//! `BVH_MISS` (`VICTORY_BVH_MISS`: every BVH node test misses, so the title's rays find nothing in structures that
//! were never built; the pictures of the two sides show what the false hits put on screen), `PLAIN_LEGACY_MUL`
//! (`VICTORY_PLAIN_LEGACY_MUL`: legacy multiplies as plain IEEE ones, no zero tests), `FAST_RCP` (`VICTORY_FAST_RCP`),
//! `GLOBAL_RUNS` (share a page-table lookup across consecutive loads from the same pointer), and
//! `LEAN` for the first seven together (the lean set of the 3 December runs). Both sides' translations are cached under their own keys; the twins are
//! made beside the pipelines from the start (twice the pipeline work while the world loads). Diagnostics: off when
//! unset, and then nothing changes but one load of a `OnceLock` per twin lookup.
//!
//! Plain std apart from the options, so its tests run everywhere.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_shader::emit::{Options, clean};

/// One change `VICTORY_SHADER_AB` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    Clean(u32, bool),
    ReadBlocks(u32),
    FastMath(bool),
    FastFlush(bool),
    FastFirst(bool),
    HalvesGroupSkip(bool),
    AtomicUmax(bool),
    NativeF16(bool),
    F16Host(bool),
    F16Lean(bool),
    BvhMiss(bool),
}

/// The changes `text` names, or why it names none.
fn parse(text: &str) -> Result<Vec<Change>, String> {
    let mut out = Vec::new();
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (on, name) = match item.strip_prefix('-') {
            Some(rest) => (false, rest.trim()),
            None => (true, item.strip_prefix('+').unwrap_or(item).trim()),
        };
        let upper = name.to_ascii_uppercase();
        let (key, value) = match upper.split_once('=') {
            Some((k, v)) => (k.trim().to_owned(), Some(v.trim().to_owned())),
            None => (upper.clone(), None),
        };
        match key.as_str() {
            "LEGACY_FCMP" => out.push(Change::Clean(clean::LEGACY_FCMP, on)),
            "GROUP_FENCE" => out.push(Change::Clean(clean::GROUP_FENCE, on)),
            "GUARD_STORES" => out.push(Change::Clean(clean::GUARD_STORES, on)),
            "LOOSE_MINMAX" => out.push(Change::Clean(clean::LOOSE_MINMAX, on)),
            "LOOSE_MED3" => out.push(Change::Clean(clean::LOOSE_MINMAX | clean::LOOSE_MED3, on)),
            "SHADER_CLEAN" => out.push(Change::Clean(clean::ALL, on)),
            "FAST_MATH" => out.push(Change::FastMath(on)),
            "FAST_FLUSH" => out.push(Change::FastFlush(on)),
            "HALVES_FAST_FIRST" => out.push(Change::FastFirst(on)),
            "HALVES_GROUP_SKIP" => out.push(Change::HalvesGroupSkip(on)),
            "ATOMIC_UMAX" => out.push(Change::AtomicUmax(on)),
            "NATIVE_F16" => out.push(Change::NativeF16(on)),
            "F16_HOST" => out.push(Change::F16Host(on)),
            "F16_LEAN" => out.push(Change::F16Lean(on)),
            "BVH_MISS" => out.push(Change::BvhMiss(on)),
            "PLAIN_LEGACY_MUL" => out.push(Change::Clean(clean::PLAIN_LEGACY_MUL, on)),
            "FAST_RCP" => out.push(Change::Clean(clean::FAST_RCP, on)),
            "GLOBAL_RUNS" => out.push(Change::Clean(clean::GLOBAL_RUNS, on)),
            "READ_BLOCKS" => {
                let n = if on {
                    match value.as_deref().map(str::parse::<u32>) {
                        Some(Ok(n)) if (1..=clean::READ_BLOCKS_MAX).contains(&n) => n,
                        _ => return Err(format!("READ_BLOCKS needs =1..={}", clean::READ_BLOCKS_MAX)),
                    }
                } else {
                    0
                };
                out.push(Change::ReadBlocks(n));
            }
            "LEAN" => out.extend([
                Change::Clean(clean::LOOSE_MINMAX, on),
                Change::Clean(clean::LEGACY_FCMP, on),
                Change::Clean(clean::GROUP_FENCE, on),
                Change::Clean(clean::ALL, on),
                Change::FastMath(on),
                Change::FastFlush(on),
                Change::FastFirst(on),
            ]),
            _ => return Err(format!("{name}: not a translation switch VICTORY_SHADER_AB knows")),
        }
    }
    if out.is_empty() {
        return Err("names no change".into());
    }
    Ok(out)
}

/// `a` with `changes` made.
fn apply(a: Options, changes: &[Change]) -> Options {
    let mut b = a;
    for c in changes {
        match *c {
            Change::Clean(bits, true) => b.shader_clean |= bits,
            Change::Clean(bits, false) => b.shader_clean &= !bits,
            Change::ReadBlocks(n) => {
                b.shader_clean = (b.shader_clean & !clean::READ_BLOCKS) | (n << clean::READ_BLOCKS_SHIFT);
            }
            Change::FastMath(on) => b.fast_math = on,
            Change::FastFlush(on) => b.fast_flush = on,
            Change::FastFirst(on) => b.halves_fast_first = on,
            Change::HalvesGroupSkip(on) => b.halves_group_skip = on,
            Change::AtomicUmax(on) => b.atomic_umax = on,
            Change::NativeF16(on) => b.native_f16 = on,
            Change::F16Host(on) => b.f16_host = on,
            Change::F16Lean(on) => b.f16_lean = on,
            Change::BvhMiss(on) => b.bvh_miss = on,
        }
    }
    b
}

/// The changes, when the switch is set, names some, and the Metal route runs.
fn changes() -> Option<&'static [Change]> {
    static CHANGES: OnceLock<Option<Vec<Change>>> = OnceLock::new();
    CHANGES
        .get_or_init(|| {
            let text = std::env::var("VICTORY_SHADER_AB").ok()?;
            #[cfg(windows)]
            if !crate::metal::on() {
                tracing::warn!("VICTORY_SHADER_AB is for the Metal route (VICTORY_GPU=metal): off");
                return None;
            }
            match parse(&text) {
                Ok(c) => {
                    tracing::info!(changes = ?c, "VICTORY_SHADER_AB: every pipeline gets a twin translated with these changes, used while VICTORY_AB's side is B");
                    if std::env::var("VICTORY_AB").is_err() {
                        tracing::warn!("VICTORY_SHADER_AB without VICTORY_AB=none:<seconds>: the side never flips, the twins go unused");
                    }
                    Some(c)
                }
                Err(e) => {
                    tracing::error!(error = %e, "VICTORY_SHADER_AB refused: off");
                    None
                }
            }
        })
        .as_deref()
}

/// Twin lookups: on side A, on side B, and on side B with the twin not (yet) made (those draws are dropped).
static USED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A pipeline with a twin looked up for a draw or dispatch on side `b`, found or not.
pub(crate) fn used(b: bool, made: bool) {
    USED[usize::from(b)].fetch_add(1, Relaxed);
    if b && !made {
        USED[2].fetch_add(1, Relaxed);
    }
}

/// The 5 s line (from the frame summary): that side B really draws with the twins is read here.
pub(crate) fn report() {
    if !on() {
        return;
    }
    let n: [u64; 3] = std::array::from_fn(|i| USED[i].swap(0, Relaxed));
    tracing::info!(side_a = n[0], side_b = n[1], side_b_not_made = n[2], "VICTORY_SHADER_AB: pipeline lookups by side (5 s)");
}

/// Whether pipelines get twins.
pub(crate) fn on() -> bool {
    changes().is_some()
}

/// The programs `raw` lists: 16 hex digits each (the first 16 of the container's blake3, as
/// `VICTORY_SHADER_NAMES` and the `VICTORY_*_PROGRAMS` lists name them), commas between.
#[cfg(any(windows, test))]
fn program_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

/// Whether the program `hash` gets a side-B twin: every program, unless `VICTORY_SHADER_AB_PROGRAMS=<hash>,...`
/// names some; then only those. A pipeline with any program left out keeps its one translation on both sides, so a
/// change can be judged for a few programs while every other shader stays on its warm cache entry (a change made to
/// every program translates the whole title again).
#[cfg(windows)]
pub(crate) fn listed(hash: &str) -> bool {
    static LIST: OnceLock<Option<Vec<String>>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let raw = std::env::var("VICTORY_SHADER_AB_PROGRAMS").ok()?;
        let v = program_list(&raw);
        tracing::info!(
            programs = v.len(),
            "VICTORY_SHADER_AB_PROGRAMS: only these programs get side-B twins"
        );
        Some(v)
    });
    list.as_ref().is_none_or(|v| v.iter().any(|x| x == hash))
}

/// Side B's translation options: apply the changes to the same base the unmodified program uses.
#[cfg(windows)]
pub(crate) fn options(container: &[u8]) -> Options {
    if let Some(base) = crate::mac_switches::program_options_override(container) {
        return apply(base, changes().unwrap_or(&[]));
    }
    static B: OnceLock<Options> = OnceLock::new();
    *B.get_or_init(|| apply(crate::shader_cache::runtime_options(), changes().unwrap_or(&[])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_umax_twin_changes_only_its_option() {
        let base = Options { atomic_locks: true, atomic_lock_rounds: true, ..Options::default() };
        let enabled = apply(base, &parse("ATOMIC_UMAX").unwrap());
        assert!(enabled.atomic_umax);
        assert!(enabled.atomic_locks && enabled.atomic_lock_rounds);
        assert_eq!(apply(enabled, &parse("-ATOMIC_UMAX").unwrap()), base);
    }

    #[test]
    fn group_skip_twin_changes_only_the_group_skip_option() {
        let base = Options {
            halves_whole_wave: true,
            halves_whole_wave_no_lds: true,
            halves_fast_first: true,
            shader_clean: clean::PLAIN_LEGACY_MUL | clean::FAST_RCP,
            ..Options::default()
        };
        let group_skip = apply(base, &parse("HALVES_GROUP_SKIP").unwrap());
        assert_eq!(group_skip, Options { halves_group_skip: true, ..base });
        assert_eq!(apply(group_skip, &parse("-HALVES_GROUP_SKIP").unwrap()), base);
    }

    #[test]
    fn program_lists_keep_only_whole_hashes() {
        assert_eq!(
            program_list(" F8425D3C03DF62A0,e4576c6eca0f8ce3 ,short,0709e8356abd9082x,"),
            vec!["f8425d3c03df62a0".to_owned(), "e4576c6eca0f8ce3".to_owned()]
        );
        assert!(program_list("").is_empty());
    }

    #[test]
    fn names_turn_switches_on_and_off() {
        let c = parse("LEGACY_FCMP, -loose_minmax,FAST_MATH, read_blocks=16, global_runs").unwrap();
        assert_eq!(
            c,
            vec![
                Change::Clean(clean::LEGACY_FCMP, true),
                Change::Clean(clean::LOOSE_MINMAX, false),
                Change::FastMath(true),
                Change::ReadBlocks(16),
                Change::Clean(clean::GLOBAL_RUNS, true),
            ]
        );
        let a = Options { shader_clean: clean::LOOSE_MINMAX | (3 << clean::READ_BLOCKS_SHIFT), ..Options::default() };
        let b = apply(a, &c);
        assert_eq!(b.shader_clean, clean::LEGACY_FCMP | (16 << clean::READ_BLOCKS_SHIFT) | clean::GLOBAL_RUNS);
        assert!(b.fast_math && !b.fast_flush);
        assert_eq!(apply(b, &parse("-READ_BLOCKS,-LEGACY_FCMP,-GLOBAL_RUNS").unwrap()).shader_clean, 0);
    }

    #[test]
    fn lean_is_the_seven_together() {
        let b = apply(Options::default(), &parse("LEAN").unwrap());
        assert_eq!(b.shader_clean, clean::LOOSE_MINMAX | clean::LEGACY_FCMP | clean::GROUP_FENCE | clean::ALL);
        assert!(b.fast_math && b.fast_flush && b.halves_fast_first && !b.native_f16);
        let a = apply(b, &parse("-LEAN").unwrap());
        assert_eq!((a.shader_clean, a.fast_math, a.fast_flush, a.halves_fast_first), (0, false, false, false));
    }

    #[test]
    fn plain_legacy_mul_and_fast_rcp_are_their_own_bits() {
        let a = Options { shader_clean: clean::LEGACY_FCMP | clean::LOOSE_MINMAX, ..Options::default() };
        let b = apply(a, &parse("plain_legacy_mul, FAST_RCP").unwrap());
        assert_eq!(b.shader_clean, a.shader_clean | clean::PLAIN_LEGACY_MUL | clean::FAST_RCP);
        assert!(!b.fast_math && !b.bvh_miss);
        assert_eq!(apply(b, &parse("-PLAIN_LEGACY_MUL,-fast_rcp").unwrap()).shader_clean, a.shader_clean);
        let c = apply(a, &parse("FAST_RCP").unwrap());
        assert_eq!(c.shader_clean, a.shader_clean | clean::FAST_RCP);
    }

    #[test]
    fn bvh_miss_turns_on_and_off_alone() {
        let b = apply(Options::default(), &parse("bvh_miss").unwrap());
        assert!(b.bvh_miss);
        assert_eq!((b.shader_clean, b.fast_math), (0, false));
        assert!(!apply(b, &parse("-BVH_MISS").unwrap()).bvh_miss);
    }

    #[test]
    fn f16_host_turns_on_and_off_and_combines_with_native_f16() {
        let b = apply(Options::default(), &parse("NATIVE_F16,F16_HOST").unwrap());
        assert!(b.native_f16 && b.f16_host && !b.f16_lean);
        let c = apply(b, &parse("-f16_host").unwrap());
        assert!(c.native_f16 && !c.f16_host);
    }

    #[test]
    fn unknown_names_and_bad_values_are_refused() {
        assert!(parse("BOUNDS").is_err());
        assert!(parse("READ_BLOCKS").is_err());
        assert!(parse("READ_BLOCKS=99").is_err());
        assert!(parse(" , ").is_err());
    }
}
