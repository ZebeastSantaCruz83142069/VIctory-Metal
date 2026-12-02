//! Read-only capture scan, the first check for any shader-fix port: runs our
//! own front end (`range::build` + `resource::track`) over every shader
//! container (`*.cdxil`) in `CAPTURE_SCAN_DIR` and counts the constructs a
//! fix changes; one line per shader goes to `CAPTURE_SCAN_OUT`. Ignored by
//! default and does nothing without `CAPTURE_SCAN_DIR`. It reads game shaders
//! in place (frame recordings under state/<folder>/captures/, CLAUDE.md rule 3):
//! never point CAPTURE_SCAN_OUT into the repository.
//! First use (28 Nov): upstream #3715 (an inverted immediate-sampler LOD
//! range) and #3716 (texel coordinates with explicit gradients;
//! FORCE_UNNORMALIZED immediate samplers): 0 cases in 19,108 containers.
//! Usage: CAPTURE_SCAN_DIR=<captures>/containers CAPTURE_SCAN_OUT=<file outside git>
//!   cargo test -p victory-shader --lib capture_scan -- --ignored --nocapture
use crate::gfx10::Fields;
use crate::native::HwStage;
use crate::resource::{Role, Source};
use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Default)]
struct Tally {
    hits: BTreeMap<&'static str, (usize, usize)>,
}

impl Tally {
    fn add(&mut self, what: &'static str, n: usize) {
        if n > 0 {
            let e = self.hits.entry(what).or_default();
            e.0 += 1;
            e.1 += n;
        }
    }
}

#[test]
#[ignore]
fn capture_scan() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let mut per = std::fs::File::create(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let mut t = Tally::default();
    let (mut built, mut tracked, mut failed) = (0usize, 0usize, 0usize);
    let mut names = BTreeMap::<&'static str, usize>::new();
    for path in &files {
        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| scan_one(&bytes)));
        let Ok(Some(one)) = r else {
            failed += 1;
            continue;
        };
        built += 1;
        if one.tracked {
            tracked += 1;
        }
        for (n, k) in &one.names {
            *names.entry(n).or_default() += k;
        }
        let mut line = Vec::new();
        for (what, n) in &one.hits {
            t.add(what, *n);
            if *n > 0 {
                line.push(format!("{what}={n}"));
            }
        }
        if !line.is_empty() {
            writeln!(per, "{hash} {:?} tracked={} {}", one.stage, one.tracked, line.join(" "))
                .unwrap();
        }
    }
    println!(
        "containers {} built {built} tracked {tracked} unreadable {failed}",
        files.len()
    );
    for (what, (shaders, sites)) in &t.hits {
        println!("{what}: {shaders} shaders, {sites} sites");
    }
    for (n, k) in &names {
        println!("op {n}: {k}");
    }
}

struct One {
    stage: HwStage,
    tracked: bool,
    hits: Vec<(&'static str, usize)>,
    names: BTreeMap<&'static str, usize>,
}

fn scan_one(container: &[u8]) -> Option<One> {
    let c = crate::dxbc::Container::parse(container).ok()?;
    let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
    let native = crate::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))?;
    let (p, st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs).ok()?;
    let mut h = BTreeMap::<&'static str, usize>::new();
    let mut names = BTreeMap::<&'static str, usize>::new();
    // Raw ISA, no descriptor tracing: every image instruction.
    for b in &p.blocks {
        for inst in &b.insts {
            if let Fields::Image { unorm, .. } = &inst.fields {
                let n = inst.name();
                *names.entry(n).or_default() += 1;
                if *unorm {
                    *h.entry("isa_unorm_any").or_default() += 1;
                    if n.starts_with("image_sample") || n.starts_with("image_gather") {
                        *h.entry("isa_unorm_sample").or_default() += 1;
                    }
                    if matches!(n, "image_sample_d" | "image_sample_d_cl") {
                        *h.entry("isa_unorm_sample_d").or_default() += 1;
                    }
                }
                if matches!(n, "image_sample_d" | "image_sample_d_cl") {
                    *h.entry("isa_sample_d").or_default() += 1;
                }
            }
        }
    }
    let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok());
    let tracked = res.is_ok();
    if let Ok(res) = res {
        for d in res.descriptors.iter().filter(|d| d.role == Role::Sampler) {
            let inst = &p.blocks[d.site.0].insts[d.site.1];
            let name = inst.name();
            let unorm = matches!(inst.fields, Fields::Image { unorm: true, .. });
            let leaves = d.source.leaves();
            let consts: Vec<&Vec<u32>> = leaves
                .iter()
                .filter_map(|s| match s {
                    Source::Constant(w) => Some(w),
                    _ => None,
                })
                .collect();
            if consts.is_empty() {
                *h.entry("sampler_from_memory").or_default() += 1;
                continue;
            }
            *h.entry("sampler_immediate").or_default() += 1;
            let bits = |w: u32, at: u32, n: u32| w >> at & ((1 << n) - 1);
            let mut force = Vec::new();
            for w in &consts {
                if w.len() < 3 {
                    continue;
                }
                let mip = bits(w[2], 26, 2);
                let (lo, hi) = (bits(w[1], 0, 12), bits(w[1], 12, 12));
                if mip != 0 && lo > hi {
                    *h.entry("3715_inverted_lod_immediate").or_default() += 1;
                }
                if mip == 0 && lo > 0 {
                    *h.entry("info_mipnone_minlod_gt0_immediate").or_default() += 1;
                }
                force.push(w[0] & 0x8000 != 0);
            }
            let any_force = force.iter().any(|&f| f);
            if force.len() > 1 && force.iter().any(|&f| f != force[0]) {
                *h.entry("3716_mixed_force_phi_new_refusal").or_default() += 1;
            }
            if any_force {
                *h.entry("3716_force_unnormalized_immediate").or_default() += 1;
                if !unorm {
                    *h.entry("3716_force_without_inst_unorm").or_default() += 1;
                }
            }
            if matches!(name, "image_sample_d" | "image_sample_d_cl") && (unorm || any_force) {
                *h.entry("3716_unnormalized_sample_d").or_default() += 1;
            }
        }
    }
    Some(One {
        stage: native.stage,
        tracked,
        hits: h.into_iter().collect(),
        names,
    })
}

/// The translation options of a run with `shared/play.sh`'s defaults under
/// Wine (D3DMetal, 32-lane waves), for [`halves_scan`]; `hash` names the
/// container (its file name) for the per-program lists.
pub(super) fn run_options(hash: &str) -> crate::emit::Options {
    const WHOLE_WAVE_LDS: [&str; 7] = [
        "03e3e26783a5799b",
        "fd8393c7f4e0e3da",
        "7168dd781ca7efb9",
        "d2b169b82f67ec5b",
        "edb8e66237fc38e6",
        "049459e0c78e0d50",
        "11276d0c8bbe180a",
    ];
    crate::emit::Options {
        view_marks: true,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        host_wave32: true,
        narrow_waves: true,
        halves_local: true,
        halves_shared_lds: true,
        early_depth: true,
        atomic_lock_helpers: true,
        atomic_lock_keys: true,
        halves_exchange: true,
        uav_size_level0: hash == "07f451a14b13fecb",
        halves_walk: true,
        wide_loads: true,
        lds_rounds: true,
        descriptor_as_data: true,
        halves_whole_wave: true,
        halves_whole_wave_no_lds: !WHOLE_WAVE_LDS.contains(&hash),
        ..Default::default()
    }
}

/// How a translation with one switch on compares with the run's.
fn compare(
    base: &Result<crate::emit::HostShader, crate::ShaderError>,
    with: &Result<crate::emit::HostShader, crate::ShaderError>,
) -> &'static str {
    match (base, with) {
        (Ok(a), Ok(b)) if a.dxil == b.dxil => "same",
        (Ok(_), Ok(_)) => "changed",
        (Ok(_), Err(_)) => "now_refused",
        (Err(_), Ok(_)) => "now_translated",
        (Err(a), Err(b)) if a.to_string() == b.to_string() => "same",
        (Err(_), Err(_)) => "refused_otherwise",
    }
}

/// trustno1 #2389 (`Options::halves_uniform_strict`) and #2421
/// (`lower::uav_order`) over the recorded wave64 compute programs: which
/// translations the strict analysis changes, and which programs have the
/// UAV order pattern (barriers that would order it, divergent sites no
/// barrier can). One line per program with either to `CAPTURE_SCAN_OUT`.
/// Usage as [`capture_scan`], with `capture_scan::halves_scan`.
#[test]
#[ignore]
fn halves_scan() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let mut per = std::fs::File::create(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let mut tally = BTreeMap::<String, usize>::new();
    let mut add = |what: String| *tally.entry(what).or_default() += 1;
    for path in &files {
        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let wave64_cs = || {
            let c = crate::dxbc::Container::parse(&bytes).ok()?;
            let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
            let native = crate::native_programs(dxil.data).ok()?.into_iter().find(|p| {
                matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)
            })?;
            match native.io {
                crate::native::StageIo::Cs(cs) if native.wave64 => {
                    Some(cs.threads.iter().product::<u32>())
                }
                _ => None,
            }
        };
        let Some(threads) = wave64_cs() else {
            continue;
        };
        add(format!("wave64 compute, groups over 32: {}", threads > 32));
        let run = run_options(&hash);
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _ = crate::emit::halves_order_sites();
            let base = crate::emit::translate_with(&bytes, run);
            let order = crate::emit::halves_order_sites();
            let strict = crate::emit::translate_with(
                &bytes,
                crate::emit::Options {
                    halves_uniform_strict: true,
                    ..run
                },
            );
            let ordered = crate::emit::translate_with(
                &bytes,
                crate::emit::Options {
                    halves_order: true,
                    ..run
                },
            );
            (base.is_ok(), order, compare(&base, &strict), compare(&base, &ordered))
        }));
        let Ok((translated, order, strict, ordered)) = r else {
            add("panicked".into());
            continue;
        };
        add(format!("translated: {translated}"));
        add(format!("#2389 strict: {strict}"));
        add(format!("#2421 VICTORY_HALVES_ORDER=1: {ordered}"));
        let mut line = Vec::new();
        if strict != "same" {
            line.push(format!("strict={strict}"));
        }
        if let Some([barriers, unordered]) = order {
            add(format!("#2421 pattern (translated: {translated})"));
            if barriers > 0 {
                add("#2421 with barriers".into());
            }
            if unordered > 0 {
                add("#2421 with unordered sites".into());
            }
            line.push(format!("order barriers={barriers} unordered={unordered} ordered={ordered}"));
        }
        if !line.is_empty() {
            writeln!(per, "{hash} threads={threads} translated={translated} {}", line.join(" ")).unwrap();
        }
    }
    println!("containers {}", files.len());
    for (what, n) in &tally {
        println!("{what}: {n}");
    }
}

/// Mac (prep110): the clean-up passes (`Options::shader_clean`, from
/// notmytempo's `emit/bitcode/opt.rs`) over the recorded containers. Each is
/// translated with the run's options and every pass; for the module it
/// keeps, `bitcode::opt::check` gives the written instructions (joins
/// included), blocks and conditional branches and the bitcode's bytes
/// without and with the passes, whether the module is in SSA form, and
/// whether it does what it did on made-up inputs. One line per program to
/// `CAPTURE_SCAN_OUT`; totals by stage printed. Usage as [`capture_scan`],
/// with `capture_scan::shader_clean_scan`; `CAPTURE_SCAN_THREADS` (default 4).
#[test]
#[ignore]
fn shader_clean_scan() {
    use super::bitcode::opt::check;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let threads: usize = std::env::var("CAPTURE_SCAN_THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(4);
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::<(String, String)>::new());
    let tally = Mutex::new(BTreeMap::<String, [usize; 8]>::new());
    let add = |key: String, v: [usize; 8]| {
        let mut t = tally.lock().unwrap();
        let e = t.entry(key).or_default();
        for (a, b) in e.iter_mut().zip(v) {
            *a += b;
        }
    };
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(sc, || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = files.get(k) else { break };
                        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
                        let bytes = std::fs::read(path).unwrap();
                        let r = catch_unwind(AssertUnwindSafe(|| {
                            check::arm(true);
                            let options = crate::emit::Options {
                                shader_clean: crate::emit::clean::ALL,
                                ..run_options(&hash)
                            };
                            let t = crate::emit::translate_with(&bytes, options);
                            let found = t.as_ref().ok().map(|s| (s.stage, check::take(&s.dxil)));
                            check::arm(false);
                            found
                        }));
                        let line = match r {
                            Err(_) => {
                                add("panicked".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                "panicked".to_string()
                            }
                            Ok(None) => {
                                add("refused".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                continue;
                            }
                            Ok(Some((stage, None))) => {
                                add(format!("{stage:?} no report"), [1, 0, 0, 0, 0, 0, 0, 0]);
                                format!("{stage:?} no report")
                            }
                            Ok(Some((stage, Some(rep)))) => {
                                let (b, a) = (rep.before, rep.after);
                                let v = [1, b.1, a.1, b.0, a.0, b.2, a.2, 0];
                                add(format!("{stage:?}"), v);
                                add("all".into(), [1, b.1, a.1, b.0, a.0, b.2, a.2, 0]);
                                add("all bytes".into(), [1, rep.bytes_before, rep.bitcode.0, 0, 0, 0, 0, 0]);
                                let mut flags = Vec::new();
                                if let Some(d) = &rep.differs {
                                    add("differs".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                    flags.push(format!("DIFFERS {d}"));
                                }
                                if let Some(e) = &rep.ssa_before {
                                    add("ssa before".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                    flags.push(format!("ssa_before {e}"));
                                }
                                if let Some(e) = &rep.ssa_after {
                                    add("ssa after".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                    flags.push(format!("SSA_AFTER {e}"));
                                }
                                if rep.cut {
                                    add("cut".into(), [1, 0, 0, 0, 0, 0, 0, 0]);
                                    flags.push("cut".into());
                                }
                                format!(
                                    "{stage:?} insts {} {} blocks {} {} branches {} {} bytes {} {} {}",
                                    b.1, a.1, b.0, a.0, b.2, a.2, rep.bytes_before, rep.bitcode.0,
                                    flags.join(" ")
                                )
                            }
                        };
                        lines.lock().unwrap().push((hash, line));
                    }
                })
                .unwrap();
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let mut per = std::fs::File::create(&out).unwrap();
    writeln!(per, "hash stage insts_before insts_after blocks_before blocks_after branches_before branches_after bytes_before bytes_after flags").unwrap();
    for (hash, line) in &lines {
        writeln!(per, "{hash} {line}").unwrap();
    }
    println!("containers {}", files.len());
    for (what, v) in tally.into_inner().unwrap() {
        if what == "all bytes" {
            let cut = 100.0 * (v[1] as f64 - v[2] as f64) / v[1].max(1) as f64;
            println!("bitcode bytes: {} -> {} (-{cut:.1} %)", v[1], v[2]);
        } else if v[1] > 0 {
            let pct = |x: usize, y: usize| 100.0 * (x as f64 - y as f64) / x.max(1) as f64;
            println!(
                "{what}: {} programs, instructions {} -> {} (-{:.1} %), blocks {} -> {} (-{:.1} %), branches {} -> {} (-{:.1} %)",
                v[0], v[1], v[2], pct(v[1], v[2]), v[3], v[4], pct(v[3], v[4]), v[5], v[6], pct(v[5], v[6])
            );
        } else {
            println!("{what}: {}", v[0]);
        }
    }
}

/// notmytempo's shader speed-ups as ported (`Options::fast_math`,
/// `fast_flush`, `halves_fast_first`) over every recorded program: per
/// switch, which translations change, the DXIL bytes saved, and whether any
/// translation is now refused (none should be). Run on four threads (each
/// lowering's thread-local state stays on its thread). One line per changed
/// program to `CAPTURE_SCAN_OUT`. Usage as [`capture_scan`], with
/// `capture_scan::fast_scan`; `CAPTURE_SCAN_EVERY=n` takes every n-th file.
#[test]
#[ignore]
fn fast_scan() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let every: usize = std::env::var("CAPTURE_SCAN_EVERY").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let files: Vec<_> = files.into_iter().step_by(every.max(1)).collect();
    type Switch = (&'static str, fn(crate::emit::Options) -> crate::emit::Options);
    const SWITCHES: [Switch; 4] = [
        ("VICTORY_FAST_MATH=1", |o| crate::emit::Options { fast_math: true, ..o }),
        ("VICTORY_FAST_FLUSH=1", |o| crate::emit::Options { fast_flush: true, ..o }),
        ("VICTORY_HALVES_FAST_FIRST=1", |o| crate::emit::Options { halves_fast_first: true, ..o }),
        ("all three", |o| crate::emit::Options {
            fast_math: true,
            fast_flush: true,
            halves_fast_first: true,
            ..o
        }),
    ];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::<String>::new());
    // per switch: (changed, bytes before, bytes after, now refused); and per
    // stage of the changed ones
    let tally = std::sync::Mutex::new((BTreeMap::<String, (usize, i64, i64, usize)>::new(), 0usize, 0usize));
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let hash = path.file_stem().unwrap().to_string_lossy().to_string();
                    let bytes = std::fs::read(path).unwrap();
                    let run = run_options(&hash);
                    let r = catch_unwind(AssertUnwindSafe(|| {
                        let base = crate::emit::translate_with(&bytes, run);
                        let with: Vec<_> = SWITCHES
                            .iter()
                            .map(|(_, on)| crate::emit::translate_with(&bytes, on(run)))
                            .collect();
                        (base, with)
                    }));
                    let mut t = tally.lock().unwrap();
                    t.1 += 1;
                    let Ok((base, with)) = r else {
                        t.2 += 1;
                        continue;
                    };
                    let mut line = Vec::new();
                    for ((name, _), w) in SWITCHES.iter().zip(&with) {
                        let e = t.0.entry((*name).to_string()).or_default();
                        match (&base, w) {
                            (Ok(a), Ok(b)) if a.dxil != b.dxil => {
                                e.0 += 1;
                                e.1 += a.dxil.len() as i64;
                                e.2 += b.dxil.len() as i64;
                                line.push(format!("{name}:{:?}:{}->{}", a.stage, a.dxil.len(), b.dxil.len()));
                                let k = format!("{name} changed, {:?}", a.stage);
                                t.0.entry(k).or_default().0 += 1;
                            }
                            (Ok(_), Err(_)) => {
                                e.3 += 1;
                                line.push(format!("{name}:now_refused"));
                            }
                            _ => {}
                        }
                    }
                    if base.is_ok() {
                        t.0.entry("translated".into()).or_default().0 += 1;
                    }
                    drop(t);
                    if !line.is_empty() {
                        lines.lock().unwrap().push(format!("{hash} {}", line.join(" ")));
                    }
                }
            });
        }
    });
    let mut per = std::fs::File::create(&out).unwrap();
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    for l in &lines {
        writeln!(per, "{l}").unwrap();
    }
    let (t, n, panicked) = tally.into_inner().unwrap();
    println!("containers {n} panicked {panicked}");
    for (what, (changed, before, after, refused)) in &t {
        if *before > 0 {
            println!(
                "{what}: changed {changed}, DXIL {before} -> {after} bytes ({:+.2}%), now refused {refused}",
                100.0 * (*after - *before) as f64 / *before as f64
            );
        } else {
            println!("{what}: {changed} (now refused {refused})");
        }
    }
}

/// mac #805 (GDemay): a lane mask in the high word of a scalar pair read as a
/// number. One line per recorded wave64 compute program to
/// `CAPTURE_SCAN_OUT`: its hash, group size, and a hash of its translation
/// under [`run_options`] (or the refusal), so that two builds' outputs diff
/// into the programs a translator change touches. Usage as [`capture_scan`],
/// with `capture_scan::translation_hashes`.
#[test]
#[ignore]
fn translation_hashes() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let mut per = std::fs::File::create(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let (mut programs, mut refused) = (0usize, 0usize);
    for path in &files {
        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let wave64_cs = || {
            let c = crate::dxbc::Container::parse(&bytes).ok()?;
            let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
            let native = crate::native_programs(dxil.data).ok()?.into_iter().find(|p| {
                matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)
            })?;
            match native.io {
                crate::native::StageIo::Cs(cs) if native.wave64 => {
                    Some(cs.threads.iter().product::<u32>())
                }
                _ => None,
            }
        };
        let Some(threads) = wave64_cs() else {
            continue;
        };
        programs += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            match crate::emit::translate_with(&bytes, run_options(&hash)) {
                Ok(s) => {
                    let mut h = DefaultHasher::new();
                    s.dxil.hash(&mut h);
                    format!("{:016x}", h.finish())
                }
                Err(e) => format!("refused: {e}"),
            }
        }));
        let what = r.unwrap_or_else(|_| "panicked".into());
        if what.starts_with("refused") {
            refused += 1;
        }
        writeln!(per, "{hash} threads={threads} {what}").unwrap();
    }
    println!("containers {} wave64 compute {programs} refused {refused}", files.len());
}

/// Our translations of chosen recorded programs, written out for a
/// comparison with another translator's (`notes/shader-compare.md`): for
/// each container named in `COMPARE_LIST` (one hash a line; `CAPTURE_SCAN_EVERY=n`
/// with no list takes every n-th file), the run's translation
/// ([`run_options`]) as `<hash>.dxil` in `COMPARE_OUT` (outside the
/// repository: game-derived), and one line to `COMPARE_OUT/ours.tsv`: hash,
/// stage, console wave64, VGPRs, console instructions, DXIL bytes or the
/// refusal. `COMPARE_NO_MARKS=1` leaves out the write and read marks
/// (`Options::view_marks`). Usage as [`capture_scan`], with
/// `capture_scan::compare_dump`.
#[test]
#[ignore]
fn compare_dump() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("COMPARE_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let hashes: Vec<String> = match std::env::var("COMPARE_LIST") {
        Ok(list) => std::fs::read_to_string(list)
            .unwrap()
            .lines()
            .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
            .filter(|h| h.len() == 16)
            .collect(),
        Err(_) => {
            let every: usize =
                std::env::var("CAPTURE_SCAN_EVERY").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
                .map(|p| p.file_stem().unwrap().to_string_lossy().to_string())
                .collect();
            files.sort();
            files.into_iter().step_by(every.max(1)).collect()
        }
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while let Some(hash) = hashes.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(format!("{hash}.cdxil"))) else {
                        lines.lock().unwrap().push(format!("{hash}\t-\t-\t-\t-\tmissing"));
                        continue;
                    };
                    let native = catch_unwind(AssertUnwindSafe(|| {
                        let c = crate::dxbc::Container::parse(&bytes).ok()?;
                        let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
                        let n = crate::native_programs(dxil.data).ok()?.into_iter().find(|p| {
                            matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)
                        })?;
                        let insts = crate::range::build(&n.patched_code(), n.wave64, n.vgprs)
                            .ok()
                            .map(|(p, _)| p.blocks.iter().map(|b| b.insts.len()).sum::<usize>());
                        Some((format!("{:?}", n.stage), n.wave64, n.vgprs, insts))
                    }))
                    .ok()
                    .flatten();
                    let mut run = run_options(hash);
                    // COMPARE_NO_MARKS=1: the same without write and read marks (what they cost in code).
                    if std::env::var("COMPARE_NO_MARKS").is_ok_and(|v| v == "1") {
                        run.view_marks = false;
                    }
                    let made = catch_unwind(AssertUnwindSafe(|| crate::emit::translate_with(&bytes, run)));
                    let (stage, w64, vgprs, insts) = native
                        .map(|(s, w, v, i)| (s, w.to_string(), v.to_string(), i.map_or("-".into(), |i| i.to_string())))
                        .unwrap_or(("-".into(), "-".into(), "-".into(), "-".into()));
                    let what = match made {
                        Ok(Ok(h)) => {
                            std::fs::write(out.join(format!("{hash}.dxil")), &h.dxil).unwrap();
                            h.dxil.len().to_string()
                        }
                        Ok(Err(e)) => format!("refused: {e}").replace(['\t', '\n'], " "),
                        Err(_) => "panicked".into(),
                    };
                    lines.lock().unwrap().push(format!("{hash}\t{stage}\t{w64}\t{vgprs}\t{insts}\t{what}"));
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let mut f = std::fs::File::create(out.join("ours.tsv")).unwrap();
    for l in &lines {
        writeln!(f, "{l}").unwrap();
    }
    println!("programs {}", lines.len());
}

/// The console instructions of the programs in `COMPARE_LIST`, by name: one
/// line a program and name to `COMPARE_OUT/ops.tsv` (hash, name, count).
/// Usage as [`compare_dump`], with `capture_scan::compare_ops`.
#[test]
#[ignore]
fn compare_ops() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("COMPARE_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let list = std::fs::read_to_string(std::env::var("COMPARE_LIST").unwrap()).unwrap();
    let mut f = std::fs::File::create(out.join("ops.tsv")).unwrap();
    for hash in list.lines().filter_map(|l| l.split_whitespace().next()).filter(|h| h.len() == 16) {
        let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(format!("{hash}.cdxil"))) else {
            continue;
        };
        let names = catch_unwind(AssertUnwindSafe(|| {
            let c = crate::dxbc::Container::parse(&bytes).ok()?;
            let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
            let n = crate::native_programs(dxil.data)
                .ok()?
                .into_iter()
                .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))?;
            let (p, _) = crate::range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
            let mut m = BTreeMap::<&'static str, usize>::new();
            for b in &p.blocks {
                for i in &b.insts {
                    *m.entry(i.name()).or_default() += 1;
                }
            }
            Some(m)
        }))
        .ok()
        .flatten();
        for (name, n) in names.unwrap_or_default() {
            writeln!(f, "{hash}\t{name}\t{n}").unwrap();
        }
    }
}

/// Mac (prep115, the marks census): what the read marks of the programs in
/// `COMPARE_LIST` (or every n-th container, as [`compare_dump`]) index by,
/// translated with the run's options ([`run_options`]): one line a program
/// to `COMPARE_OUT/marks.tsv`: hash, stage, the read marks whose heap index
/// is made of constants, of user data, of constant-buffer dwords and of
/// anything else ([`crate::emit::bitcode::MadeOf`]), the write marks,
/// whether the program binds the bitmap (marks or 64-bit atomic locks) and
/// takes descriptors from the heap itself, the read marks left out as set
/// already and those left to the host (both with `MARKS_CENSUS_HOST=1`),
/// or the refusal. Game-derived
/// counts only (no code); keep `COMPARE_OUT` outside the repository. Usage
/// as [`capture_scan`], with `capture_scan::marks_census`.
#[test]
#[ignore]
fn marks_census() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("COMPARE_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let hashes: Vec<String> = match std::env::var("COMPARE_LIST") {
        Ok(list) => std::fs::read_to_string(list)
            .unwrap()
            .lines()
            .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
            .filter(|h| h.len() == 16)
            .collect(),
        Err(_) => {
            let every: usize =
                std::env::var("CAPTURE_SCAN_EVERY").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
                .map(|p| p.file_stem().unwrap().to_string_lossy().to_string())
                .collect();
            files.sort();
            files.into_iter().step_by(every.max(1)).collect()
        }
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while let Some(hash) = hashes.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(format!("{hash}.cdxil"))) else {
                        lines.lock().unwrap().push(format!("{hash}\t-\tmissing"));
                        continue;
                    };
                    let _ = crate::emit::lower::take_mark_sites();
                    let mut options = run_options(hash);
                    // MARKS_CENSUS_HOST=1: with read marks left to the host
                    // (and repeated ones left out).
                    options.host_read_marks = std::env::var("MARKS_CENSUS_HOST").is_ok_and(|v| v == "1");
                    let made = catch_unwind(AssertUnwindSafe(|| crate::emit::translate_with(&bytes, options)));
                    let sites = crate::emit::lower::take_mark_sites();
                    let line = match made {
                        Ok(Ok(h)) => format!(
                            "{hash}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                            h.stage,
                            sites[0],
                            sites[1],
                            sites[2],
                            sites[3],
                            sites[4],
                            u8::from(h.view_marks),
                            u8::from(h.heap),
                            sites[5],
                            sites[6]
                        ),
                        Ok(Err(e)) => format!("{hash}\t-\trefused: {e}").replace('\n', " "),
                        Err(_) => format!("{hash}\t-\tpanicked"),
                    };
                    lines.lock().unwrap().push(line);
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let mut f = std::fs::File::create(out.join("marks.tsv")).unwrap();
    for l in &lines {
        writeln!(f, "{l}").unwrap();
    }
    println!("programs {}", lines.len());
}
