//! `VICTORY_METAL_FAULT_SCAN=1` (diagnostics, off by default): which title-memory hand-out a GPU address fault came
//! from.
//!
//! A GPU address fault names only the address the GPU read (macOS writes it to
//! `/Library/Logs/DiagnosticReports/gpuEvent-<process>-<time>.ips`, "bif0_fault"; the bridge's
//! `VICTORY_METAL_FAULT_MAP=1` says where it lies among Metal's buffers, textures and heaps). The faults seen in the
//! opening streaming burst read far past the end of a small wrap (6 December, vb71-fm02: 6.7 MiB past a 64 KiB wrap,
//! in no buffer, released or live): either some GPU address handed out from that wrap was used for more bytes than
//! the wrap holds, or a texture or heap held that address (the map looked only at buffers then).
//! This records every place `memory::translate` / `translate_root_view` hands out (the call site, title address,
//! length asked for, bytes left in its wrap, GPU address), and a thread watching the bridge's error word reads each
//! new report (Wine's `Z:` is the Mac's `/`) and logs the hand-outs at or below the faulting address, with the title
//! address the fault stands for and what holds that address now; then the wraps, spans and page-table pairs near it
//! (`memory::fault_lines`, `pages::fault_lines`).
//!
//! Recording costs a hash and a map insert per hand-out that misses the per-thread filter: for hunts, not play.

use std::collections::{BTreeMap, HashSet};
use std::panic::Location;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use super::memory::Place;

/// What handed a place out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// One wrap holds the range.
    Wrap,
    /// A span over adjacent wraps holds it.
    Span,
    /// A root view through a heap pair (`translate_root_view`; no length).
    RootPair,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Wrap => "wrap",
            Kind::Span => "span",
            Kind::RootPair => "root-pair",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Rec {
    len: u64,
    left: u64,
    kind: Kind,
    site: &'static Location<'static>,
    frame: u64,
    times: u32,
}

/// Hand-outs by (GPU address, title address).
static RECS: Mutex<BTreeMap<(u64, u64), Rec>> = Mutex::new(BTreeMap::new());
const MAX_RECS: usize = 4_000_000;
/// How far below a faulting address hand-outs are listed.
const REACH: u64 = 256 << 20;
/// Hand-outs listed per fault.
const LISTED: usize = 24;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_FAULT_SCAN"))
}

/// Notes that `p` was handed out for `len` bytes at title address `va` (0: unknown) by `site`.
pub(crate) fn note(site: &'static Location<'static>, va: u64, len: u64, p: &Place, kind: Kind) {
    thread_local! {
        static SEEN: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(vec![0; 8192]);
    }
    let key = (std::ptr::from_ref(site) as u64)
        ^ va.rotate_left(17)
        ^ p.gpu.rotate_left(31)
        ^ len.rotate_left(47)
        ^ (p.left as u64).rotate_left(7)
        ^ kind as u64;
    let key = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let fresh = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        let slot = (key >> 51) as usize & 8191;
        let fresh = s[slot] != key;
        s[slot] = key;
        fresh
    });
    if !fresh {
        return;
    }
    let frame = crate::frame::current();
    let mut recs = RECS.lock().unwrap_or_else(|e| e.into_inner());
    if recs.len() >= MAX_RECS {
        tracing::warn!(recs = recs.len(), "metal fault scan: hand-out record full, cleared");
        recs.clear();
    }
    let r = recs.entry((p.gpu, va)).or_insert(Rec { len, left: p.left as u64, kind, site, frame, times: 0 });
    r.times = r.times.saturating_add(1);
    if len > r.len {
        r.len = len;
        r.site = site;
        r.kind = kind;
    }
    r.left = p.left as u64;
}

/// The fault in one gpuEvent report: (address, whether a read).
pub(crate) fn parse_report(text: &str) -> Option<(u64, bool)> {
    let bif = text.find("\"bif0_fault\"")?;
    let rest = &text[bif..];
    let at = rest.find("\"address\":")? + "\"address\":".len();
    let digits: String = rest[at..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    let address = digits.parse().ok()?;
    let read = rest.find("\"is_read\":").is_some_and(|i| rest[i + "\"is_read\":".len()..].trim_start().starts_with("true"));
    Some((address, read))
}

/// The hand-outs at or below `addr` (nearest first, `LISTED` at most, within `REACH`), each with its
/// distance to `addr`.
fn below(recs: &BTreeMap<(u64, u64), Rec>, addr: u64) -> Vec<((u64, u64), Rec, u64)> {
    recs.range((addr.saturating_sub(REACH), 0)..=(addr, u64::MAX))
        .rev()
        .take(LISTED)
        .map(|(&k, &r)| (k, r, addr - k.0))
        .collect()
}

fn verdict(r: &Rec, dist: u64) -> &'static str {
    if dist < r.left {
        "inside its place"
    } else if r.len > dist {
        "PAST ITS WRAP but inside the length asked for"
    } else if r.len == 0 {
        "past its wrap (a root view: no length)"
    } else {
        "past its wrap AND past the length asked for"
    }
}

fn report(name: &str, addr: u64, read: bool) {
    let recs = RECS.lock().unwrap_or_else(|e| e.into_inner());
    let n = recs.len();
    let near = below(&recs, addr);
    drop(recs);
    tracing::warn!(
        report = name,
        address = format_args!("{addr:#x}"),
        read,
        hand_outs = n,
        frame = crate::frame::current(),
        "metal fault scan: GPU address fault"
    );
    if near.is_empty() {
        tracing::warn!("metal fault scan:   no hand-out at or within 256 MiB below the address");
    }
    for ((gpu, va), r, dist) in near {
        let meant = va.wrapping_add(dist);
        let now = super::memory::peek(meant).map_or_else(
            || "no wrap holds it now".to_string(),
            |(start, len, g)| format!("wrap {start:#x}+{len:#x} holds it now at GPU {g:#x}"),
        );
        let buffer = crate::shadow::buffer_holding(va, 1)
            .map_or_else(|| "in no title buffer".to_string(), |(s, l)| format!("title buffer {s:#x}+{l:#x}"));
        tracing::warn!(
            kind = r.kind.name(),
            site = format_args!("{}:{}", r.site.file(), r.site.line()),
            va = format_args!("{va:#x}"),
            len = format_args!("{:#x}", r.len),
            left = format_args!("{:#x}", r.left),
            gpu = format_args!("{gpu:#x}"),
            dist = format_args!("{dist:#x}"),
            first_frame = r.frame,
            times = r.times,
            verdict = verdict(&r, dist),
            meant = format_args!("{meant:#x}"),
            now = now.as_str(),
            buffer = buffer.as_str(),
            "metal fault scan:   hand-out"
        );
    }
    let mut lines = Vec::new();
    super::memory::fault_lines(addr, &mut lines);
    super::pages::fault_lines(addr, &mut lines);
    for l in lines {
        tracing::warn!("metal fault scan:   {l}");
    }
}

/// New gpuEvent reports of this process since `since`.
fn new_reports(dir: &std::path::Path, since: SystemTime, seen: &mut HashSet<String>) -> Vec<(String, u64, bool)> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("gpuEvent-victory-vm.exe-") || seen.contains(&name) {
            continue;
        }
        if e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < since) {
            continue;
        }
        seen.insert(name.clone());
        if let Ok(text) = std::fs::read_to_string(e.path())
            && let Some((addr, read)) = parse_report(&text)
        {
            out.push((name, addr, read));
        }
    }
    out
}

/// Starts the thread that waits for GPU errors and looks up their addresses.
pub(crate) fn start() {
    if !on() {
        return;
    }
    tracing::info!("metal fault scan on (VICTORY_METAL_FAULT_SCAN): hand-outs of title memory are recorded and looked up on GPU address faults");
    let since = SystemTime::now();
    let _ = std::thread::Builder::new().name("victory-faultscan".into()).spawn(move || {
        let dir = std::path::Path::new(r"Z:\Library\Logs\DiagnosticReports");
        let mut seen = HashSet::new();
        // Reports already there are not this run's.
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            seen.insert(e.file_name().to_string_lossy().into_owned());
        }
        let mut errors = super::ERRORS.load(Ordering::Relaxed);
        let mut reports = 0;
        while reports < 8 {
            std::thread::sleep(Duration::from_millis(50));
            let e = super::ERRORS.load(Ordering::Relaxed);
            if e == errors {
                continue;
            }
            errors = e;
            for _ in 0..60 {
                std::thread::sleep(Duration::from_millis(50));
                let found = new_reports(dir, since, &mut seen);
                if found.is_empty() {
                    continue;
                }
                for (name, addr, read) in found {
                    report(&name, addr, read);
                    reports += 1;
                }
                break;
            }
        }
        tracing::info!("metal fault scan: 8 faults looked up; no more");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_gpu_event_report() {
        let text = r#"{"bug_type":"284"}
{"guilty_dm":3,"bif0_fault":{"is_read":true,"vmid":2,"address":111999993088,"type":1},"other":1}"#;
        assert_eq!(parse_report(text), Some((111_999_993_088, true)));
        let write = r#"{"bif0_fault":{"is_read":false,"address": 4288685056}}"#;
        assert_eq!(parse_report(write), Some((4_288_685_056, false)));
        assert_eq!(parse_report(r#"{"guilty_dm":3}"#), None);
    }

    #[test]
    fn lists_hand_outs_below_nearest_first() {
        let site = Location::caller();
        let rec = |len, left| Rec { len, left, kind: Kind::Wrap, site, frame: 0, times: 1 };
        let mut recs = BTreeMap::new();
        recs.insert((0x1000, 0xa000), rec(0x100, 0x100));
        recs.insert((0x8000, 0xb000), rec(0x8000, 0x1000));
        recs.insert((0x9000_0000, 0xc000), rec(4, 4));
        let near = below(&recs, 0x9000);
        assert_eq!(near.len(), 2);
        assert_eq!((near[0].0, near[0].2), ((0x8000, 0xb000), 0x1000));
        assert_eq!(verdict(&near[0].1, near[0].2), "PAST ITS WRAP but inside the length asked for");
        assert_eq!(verdict(&near[1].1, near[1].2), "past its wrap AND past the length asked for");
        assert_eq!(verdict(&rec(0, 0x100), 0x10), "inside its place");
    }
}
