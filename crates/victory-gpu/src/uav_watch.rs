//! mac: `VICTORY_METAL_UAV_WATCH_ONLY` and `VICTORY_METAL_UAV_WATCH_LOG`,
//! which narrow and explain `VICTORY_METAL_UAV_WATCH` (`crate::list::metal`:
//! the write watch is told of GPU writes through buffer UAVs once their
//! segment finishes).
//!
//! `VICTORY_METAL_UAV_WATCH=2` took the coarse-mip garbage (a poster, towels
//! and a trash can wrong from a distance) and the blue and purple glitter on
//! bunk blankets out of a cell run (vb63-cell-uav2, 5 December): title memory
//! the GPU rewrote under textures uploaded before, which the CPU's write watch
//! never sees. But it tells the watch of every buffer UAV every pass binds:
//! the world took 281 s to load instead of 63 s, and gameplay lost ~2 fps.
//!
//! `VICTORY_METAL_UAV_WATCH_ONLY=<name or hash>[,...]`: only pipelines with a
//! shader whose container holds one of the names (`CS_UavMemMove`), or whose
//! hash (16 hex digits, as logged) is listed, are watched. Unset or empty:
//! every pipeline, as before.
//!
//! `VICTORY_METAL_UAV_WATCH_LOG=1` (diagnostics): every 5 s, the programs whose
//! buffer UAVs held tracked pages when they were recorded, with their writes
//! and pages a frame: the ones whose writes the watch needs to hear of.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// [`only`]'s rule: the comma list, trimmed, empty entries dropped.
fn parse(value: &str) -> Vec<String> {
    value.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

/// Whether an entry is a program hash as logged (16 hex digits).
fn is_hash(entry: &str) -> bool {
    entry.len() == 16 && entry.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Whether the shader container `container`, `hash` as logged, is one an
/// entry of the list names.
fn matches<'a>(list: &'a [String], hash: &str, container: &[u8]) -> Option<&'a str> {
    list.iter()
        .find(|entry| {
            if is_hash(entry) {
                entry.eq_ignore_ascii_case(hash)
            } else {
                container.windows(entry.len()).any(|w| w == entry.as_bytes())
            }
        })
        .map(String::as_str)
}

/// `VICTORY_METAL_UAV_WATCH_ONLY`, read once: `None` is every pipeline.
fn only() -> Option<&'static [String]> {
    static ONLY: OnceLock<Option<Vec<String>>> = OnceLock::new();
    ONLY.get_or_init(|| {
        let list = parse(&std::env::var("VICTORY_METAL_UAV_WATCH_ONLY").ok()?);
        if list.is_empty() {
            return None;
        }
        tracing::info!(
            only = ?list,
            "VICTORY_METAL_UAV_WATCH_ONLY: the write watch is told of the buffer UAV writes of these programs only"
        );
        Some(list)
    })
    .as_deref()
}

/// The programs seen so far that the list names, by their hash as logged.
static WATCHED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// The title passed the shader container `container` for the first time,
/// `hash` as logged: remembered if `VICTORY_METAL_UAV_WATCH_ONLY` names it.
pub(crate) fn note_program(hash: &str, container: &[u8]) {
    let Some(list) = only() else {
        return;
    };
    if let Some(entry) = matches(list, hash, container) {
        tracing::info!(hash, entry, "VICTORY_METAL_UAV_WATCH_ONLY: this program's buffer UAV writes are watched");
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(hash.to_owned());
    }
}

/// Whether a title pipeline of the shaders with these hashes is watched:
/// always while `VICTORY_METAL_UAV_WATCH_ONLY` is unset.
pub(crate) fn follows<'a>(mut hashes: impl Iterator<Item = &'a str>) -> bool {
    if only().is_none() {
        return true;
    }
    let watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched.as_ref().is_some_and(|w| hashes.any(|hash| w.contains(hash)))
}

/// `VICTORY_METAL_UAV_WATCH_LOG=1`, read once.
pub(crate) fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_UAV_WATCH_LOG").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
        if on {
            tracing::info!(
                "VICTORY_METAL_UAV_WATCH_LOG=1: every 5 s, the programs whose buffer UAVs hold tracked pages"
            );
        }
        on
    })
}

/// Writes and tracked pages since the last [`log`], by the shaders' hashes.
static SEEN: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);

/// A buffer UAV of the pipeline of shaders `hashes` held `pages` tracked
/// pages when it was recorded (`VICTORY_METAL_UAV_WATCH_LOG`).
pub(crate) fn note_write<'a>(hashes: impl Iterator<Item = &'a str>, pages: usize) {
    let key = hashes.collect::<Vec<_>>().join("+");
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let entry = seen.get_or_insert_with(HashMap::new).entry(key).or_default();
    entry.0 += 1;
    entry.1 += pages as u64;
}

/// The line for `seen` over `frames` frames: the twelve programs with the
/// most pages first.
fn line(seen: HashMap<String, (u64, u64)>, frames: f64) -> String {
    let mut rows: Vec<(String, u64, u64)> = seen.into_iter().map(|(k, (w, p))| (k, w, p)).collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let frames = frames.max(1.0);
    let shown: Vec<String> = rows
        .iter()
        .take(12)
        .map(|(k, w, p)| format!("{k} {:.1} writes {:.0} pages", *w as f64 / frames, *p as f64 / frames))
        .collect();
    format!(
        "VICTORY_METAL_UAV_WATCH_LOG: buffer UAVs over tracked pages a frame, by program ({} programs): {}",
        rows.len(),
        shown.join("; ")
    )
}

/// Logs and clears what [`note_write`] gathered over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !log_on() {
        return;
    }
    let Some(seen) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    tracing::info!("{}", line(seen, frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_names_programs_by_name_or_hash() {
        let list = parse(" CS_UavMemMove, ,11c215a5997ddcc1,CS_CopyTile2D ");
        assert_eq!(list, ["CS_UavMemMove", "11c215a5997ddcc1", "CS_CopyTile2D"]);
        assert!(is_hash("11c215a5997ddcc1") && !is_hash("CS_UavMemMove") && !is_hash("11c215a5997ddcc"));
        let container = b"DXBC....CS_UavMemMove_9eb10a25_Wrapped....";
        assert_eq!(matches(&list, "0000000000000000", container), Some("CS_UavMemMove"));
        assert_eq!(matches(&list, "11C215A5997DDCC1", b"no name here"), Some("11c215a5997ddcc1"));
        assert_eq!(matches(&list, "0000000000000000", b"CS_CopyTile2D_FromFallback"), Some("CS_CopyTile2D"));
        assert_eq!(matches(&list, "0000000000000000", b"CS_DefragHeap_ComputeRelocations"), None);
    }

    #[test]
    fn the_log_line_puts_the_most_pages_first() {
        let mut seen = HashMap::new();
        seen.insert("aaaaaaaaaaaaaaaa".to_owned(), (10, 20));
        seen.insert("bbbbbbbbbbbbbbbb".to_owned(), (2, 400));
        let line = line(seen, 2.0);
        assert!(line.contains("(2 programs)"), "{line}");
        let (b, a) = (line.find("bbbb").unwrap(), line.find("aaaa").unwrap());
        assert!(b < a, "{line}");
        assert!(line.contains("bbbbbbbbbbbbbbbb 1.0 writes 200 pages"), "{line}");
    }
}
