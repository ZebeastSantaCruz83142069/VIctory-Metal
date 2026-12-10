//! A disk cache of Metal Shader Converter's results
//! (`VICTORY_METAL_CACHE=1`, or the folder to use; off when unset).
//!
//! A conversion takes 45 ms on an idle M5 Pro (DECISIONS D8), but about a
//! second on a base M5 while the title runs: the converters run at
//! background QoS, so most of a run's thousands of stages were still queued
//! when it ended. Each result (or refusal) is kept under the BLAKE3 hash of
//! everything the conversion reads: the converter library, this crate's
//! conversion settings ([`SETTINGS`]), and the job's stage, flags, root
//! signature, input layout and DXIL. A later run reads it back instead.
//!
//! The default folder is `~/Library/Caches/victory-metal/msc`, outside the
//! repository (the files hold metallibs made from the title's shaders). It
//! has no size bound (about 250-350 MB after two sessions of the title);
//! deleting it is safe at any time the game is not running, and costs only
//! the conversions again. Entries of another file format, which no key of
//! this build can name, are deleted once a run, in the background
//! ([`sweep`]), as are writes a crash left half done.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::msc::{Converted, Emulation, Input};

const MAGIC: &[u8; 4] = b"VMSC";
/// The layout of a cache file (2: with a compute stage's threadgroup size).
const FORMAT: u32 = 2;
/// Changes with any change to how `msc::convert` converts (target OS, GPU
/// family, entry point, stage-in mode, emulation): old entries then stop
/// matching (2: mesh and amplification stages' threadgroup sizes).
const SETTINGS: u32 = 2;

/// What a conversion reads, besides the converter itself.
pub struct Request<'a> {
    pub dxil: &'a [u8],
    pub stage: u32,
    pub flags: u32,
    pub params: &'a [u8],
    pub samplers: &'a [u8],
    pub inputs: &'a [Input],
    pub emulation: bool,
}

static READ: AtomicU64 = AtomicU64::new(0);
static CONVERTED: AtomicU64 = AtomicU64::new(0);

/// The cache folder, from `VICTORY_METAL_CACHE`: unset, empty or `0` is
/// off, `1` the default folder, anything else the folder itself.
fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = folder(
            std::env::var("VICTORY_METAL_CACHE").ok().as_deref(),
            std::env::var_os("HOME").map(PathBuf::from),
        )?;
        eprintln!(
            "victory-metal: conversion cache in {} (converter {})",
            dir.display(),
            crate::msc::library_path().unwrap_or_else(|| "not loaded".into())
        );
        let swept = dir.clone();
        let _ = std::thread::Builder::new()
            .name("victory-metal cache sweep".into())
            .spawn(move || {
                let (entries, bytes) = sweep(&swept, std::time::Duration::from_secs(3600));
                if entries > 0 {
                    eprintln!(
                        "victory-metal: conversion cache: {entries} entries of another format deleted ({} MB)",
                        bytes >> 20
                    );
                }
            });
        Some(dir)
    })
    .as_deref()
}

/// [`dir`]'s rule.
fn folder(setting: Option<&str>, home: Option<PathBuf>) -> Option<PathBuf> {
    match setting? {
        "" | "0" => None,
        "1" => Some(home?.join("Library/Caches/victory-metal/msc")),
        path => Some(PathBuf::from(path)),
    }
}

/// The identity of the converter library in use (`msc::library_path`: in
/// the game, D3DMetal's own copy): its path, size and modification time, so
/// a CrossOver or D3DMetal update converts again.
fn converter() -> &'static [u8] {
    static ID: OnceLock<Vec<u8>> = OnceLock::new();
    ID.get_or_init(|| {
        let Some(path) = crate::msc::library_path() else {
            return b"?".to_vec();
        };
        let Ok(m) = std::fs::metadata(&path) else {
            return path.into_bytes();
        };
        let modified = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let mut id = path.into_bytes();
        id.extend_from_slice(&m.len().to_le_bytes());
        id.extend_from_slice(&modified.to_le_bytes());
        id
    })
}

/// The BLAKE3 hash of everything `r`'s conversion reads.
fn key(r: &Request<'_>, converter: &[u8]) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    part(MAGIC);
    part(&FORMAT.to_le_bytes());
    part(&SETTINGS.to_le_bytes());
    part(converter);
    part(&r.stage.to_le_bytes());
    part(&r.flags.to_le_bytes());
    part(&[r.emulation as u8]);
    part(r.params);
    part(r.samplers);
    part(&(r.inputs.len() as u32).to_le_bytes());
    for i in r.inputs {
        part(i.name.as_bytes());
        for v in [i.index, i.format, i.slot, i.offset, i.step_rate, i.class] {
            part(&v.to_le_bytes());
        }
    }
    part(r.dxil);
    h.finalize()
}

/// A cache file's bytes: the conversion's result, or its refusal.
fn encode(made: &Result<Converted, String>) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&FORMAT.to_le_bytes());
    let mut bytes = |b: &[u8]| {
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
        out.extend_from_slice(b);
    };
    match made {
        Ok(c) => {
            let e = &c.emulation;
            let mut head = vec![0u8];
            for v in [
                e.vertex_output_bytes,
                e.max_primitives,
                e.payload_bytes,
                e.input_primitive,
            ] {
                head.extend_from_slice(&v.to_le_bytes());
            }
            head.push(c.stage_in.is_some() as u8);
            head.push(c.threads.is_some() as u8);
            for v in c.threads.unwrap_or_default() {
                head.extend_from_slice(&v.to_le_bytes());
            }
            bytes(&head);
            bytes(&c.metallib);
            bytes(c.stage_in.as_deref().unwrap_or_default());
        }
        Err(why) => {
            bytes(&[1]);
            bytes(why.as_bytes());
        }
    }
    out
}

/// [`encode`]'s bytes read back; `None` when they are not a whole entry.
fn decode(data: &[u8]) -> Option<Result<Converted, String>> {
    let rest = data.strip_prefix(MAGIC)?;
    let (format, mut rest) = rest.split_at_checked(4)?;
    if u32::from_le_bytes(format.try_into().ok()?) != FORMAT {
        return None;
    }
    let mut next = || -> Option<&[u8]> {
        let (len, tail) = rest.split_at_checked(8)?;
        let len = usize::try_from(u64::from_le_bytes(len.try_into().ok()?)).ok()?;
        let (b, tail) = tail.split_at_checked(len)?;
        rest = tail;
        Some(b)
    };
    let head = next()?;
    let made = match head.first()? {
        0 if head.len() == 31 => {
            let word =
                |k: usize| u32::from_le_bytes(head[1 + 4 * k..5 + 4 * k].try_into().unwrap());
            let metallib = next()?.to_vec();
            let stage_in = next()?.to_vec();
            Ok(Converted {
                metallib,
                stage_in: (head[17] != 0).then_some(stage_in),
                threads: (head[18] != 0).then(|| {
                    std::array::from_fn(|k| {
                        u32::from_le_bytes(head[19 + 4 * k..23 + 4 * k].try_into().unwrap())
                    })
                }),
                emulation: Emulation {
                    vertex_output_bytes: word(0),
                    max_primitives: word(1),
                    payload_bytes: word(2),
                    input_primitive: word(3),
                },
            })
        }
        1 => Err(String::from_utf8_lossy(next()?).into_owned()),
        _ => return None,
    };
    rest.is_empty().then_some(made)
}

/// `r`'s conversion: read from the cache when it is there, else made by
/// `convert` and kept. Without a cache folder, just `convert`.
pub fn convert(
    r: &Request<'_>,
    convert: impl FnOnce() -> Result<Converted, String>,
) -> Result<Converted, String> {
    let Some(dir) = dir() else {
        return convert();
    };
    let hex = key(r, converter()).to_hex();
    let path = dir.join(&hex[..2]).join(format!("{hex}.msc"));
    if let Some(made) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
        READ.fetch_add(1, Relaxed);
        report(dir);
        return made;
    }
    let made = convert();
    CONVERTED.fetch_add(1, Relaxed);
    if let Err(e) = store(&path, &encode(&made)) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("victory-metal: conversion cache not written: {e}"));
    }
    report(dir);
    made
}

/// Writes a cache file whole (to a file of its own, then renamed), so a
/// reader never sees part of one.
fn store(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static TEMP: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        TEMP.fetch_add(1, Relaxed)
    ));
    std::fs::write(&temp, bytes)?;
    std::fs::rename(&temp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp);
    })
}

/// Deletes the entries under `dir` whose file format is not [`FORMAT`]
/// (their keys hashed another format, so no lookup meets them again), and
/// half-written `.tmp` files older than `stale`; returns how many files and
/// bytes went. Only each file's first 8 bytes are read.
fn sweep(dir: &Path, stale: std::time::Duration) -> (u64, u64) {
    use std::io::Read;
    let (mut files, mut bytes) = (0, 0);
    let Ok(subdirs) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    for sub in subdirs.flatten() {
        let Ok(entries) = std::fs::read_dir(sub.path()) else {
            continue;
        };
        for e in entries.flatten() {
            let path = e.path();
            let Ok(meta) = e.metadata() else { continue };
            let gone = match path.extension().and_then(|x| x.to_str()) {
                Some("msc") => {
                    let mut head = [0u8; 8];
                    std::fs::File::open(&path)
                        .and_then(|mut f| f.read_exact(&mut head))
                        .is_ok_and(|()| head[..4] != MAGIC[..] || head[4..] != FORMAT.to_le_bytes())
                }
                Some("tmp") => meta
                    .modified()
                    .ok()
                    .and_then(|m| m.elapsed().ok())
                    .is_some_and(|age| age > stale),
                _ => false,
            };
            if gone && std::fs::remove_file(&path).is_ok() {
                files += 1;
                bytes += meta.len();
            }
        }
    }
    (files, bytes)
}

/// Every 250 lookups, a line in the log: how many were read, how many made.
fn report(dir: &Path) {
    let (read, converted) = (READ.load(Relaxed), CONVERTED.load(Relaxed));
    if (read + converted).is_multiple_of(250) {
        eprintln!(
            "victory-metal: conversion cache {}: {read} read, {converted} converted",
            dir.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn converted(stage_in: Option<Vec<u8>>) -> Converted {
        Converted {
            metallib: vec![1, 2, 3, 4, 5],
            stage_in,
            emulation: Emulation {
                vertex_output_bytes: 48,
                max_primitives: 32,
                payload_bytes: 16_256,
                input_primitive: 3,
            },
            threads: Some([8, 4, 2]),
        }
    }

    fn same(a: &Result<Converted, String>, b: &Result<Converted, String>) -> bool {
        match (a, b) {
            (Ok(a), Ok(b)) => {
                (&a.metallib, &a.stage_in, a.emulation, a.threads)
                    == (&b.metallib, &b.stage_in, b.emulation, b.threads)
            }
            (Err(a), Err(b)) => a == b,
            _ => false,
        }
    }

    /// The sweep deletes entries of another format and stale half-written
    /// files, and keeps this format's entries and anything else.
    #[test]
    fn the_sweep_deletes_other_formats_and_stale_temps() {
        let dir = std::env::temp_dir().join(format!("victory-msc-sweep-{}", std::process::id()));
        let sub = dir.join("ab");
        std::fs::create_dir_all(&sub).unwrap();
        let current = encode(&Ok(converted(None)));
        let mut old = current.clone();
        old[4..8].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(sub.join("keep.msc"), &current).unwrap();
        std::fs::write(sub.join("old.msc"), &old).unwrap();
        std::fs::write(sub.join("short.msc"), b"VM").unwrap();
        std::fs::write(sub.join("half.msc.1-0.tmp"), b"x").unwrap();
        std::fs::write(sub.join("notes.txt"), b"x").unwrap();
        // Temps younger than the limit stay (another run may be writing them).
        assert_eq!(
            sweep(&dir, std::time::Duration::from_secs(3600)),
            (1, old.len() as u64)
        );
        assert!(sub.join("half.msc.1-0.tmp").exists());
        assert_eq!(sweep(&dir, std::time::Duration::ZERO), (1, 1));
        let mut left: Vec<_> = std::fs::read_dir(&sub)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["keep.msc", "notes.txt", "short.msc"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn entries_read_back_whole() {
        for made in [
            Ok(converted(None)),
            Ok(converted(Some(vec![]))),
            Ok(converted(Some(vec![9; 300]))),
            Err("conversion refused (error 4)".to_string()),
        ] {
            let bytes = encode(&made);
            assert!(same(&decode(&bytes).unwrap(), &made));
            // A file cut short, or with more after it, is not an entry.
            for cut in 0..bytes.len() {
                assert!(decode(&bytes[..cut]).is_none(), "cut at {cut}");
            }
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(decode(&longer).is_none());
        }
    }

    #[test]
    fn the_key_changes_with_everything_the_conversion_reads() {
        let inputs = [Input {
            name: "POSITION".into(),
            index: 0,
            format: 6,
            slot: 0,
            offset: 0,
            step_rate: 0,
            class: 0,
        }];
        let base = Request {
            dxil: &[1, 2, 3],
            stage: 1,
            flags: 0xc01,
            params: &[4; 20],
            samplers: &[],
            inputs: &inputs,
            emulation: false,
        };
        let k = key(&base, b"msc");
        assert_eq!(k, key(&base, b"msc"));
        let mut other_inputs = inputs.clone();
        other_inputs[0].offset = 4;
        let variants = [
            key(&base, b"msc2"),
            key(
                &Request {
                    dxil: &[1, 2, 4],
                    ..base
                },
                b"msc",
            ),
            key(&Request { stage: 2, ..base }, b"msc"),
            key(
                &Request {
                    flags: 0xc00,
                    ..base
                },
                b"msc",
            ),
            key(
                &Request {
                    params: &[5; 20],
                    ..base
                },
                b"msc",
            ),
            key(
                &Request {
                    samplers: &[0; 52],
                    ..base
                },
                b"msc",
            ),
            key(
                &Request {
                    inputs: &other_inputs,
                    ..base
                },
                b"msc",
            ),
            key(
                &Request {
                    inputs: &[],
                    ..base
                },
                b"msc",
            ),
            key(
                &Request {
                    emulation: true,
                    ..base
                },
                b"msc",
            ),
            // Parts are length-prefixed: bytes moved between neighbours differ.
            key(
                &Request {
                    params: &[4; 19],
                    samplers: &[4],
                    ..base
                },
                b"msc",
            ),
        ];
        for (n, v) in variants.iter().enumerate() {
            assert_ne!(*v, k, "variant {n}");
        }
    }

    #[test]
    fn the_setting_names_the_folder() {
        let home = Some(PathBuf::from("/Users/x"));
        assert_eq!(folder(None, home.clone()), None);
        assert_eq!(folder(Some(""), home.clone()), None);
        assert_eq!(folder(Some("0"), home.clone()), None);
        assert_eq!(
            folder(Some("1"), home.clone()),
            Some(PathBuf::from("/Users/x/Library/Caches/victory-metal/msc"))
        );
        assert_eq!(folder(Some("1"), None), None);
        assert_eq!(
            folder(Some("/tmp/msc"), home),
            Some(PathBuf::from("/tmp/msc"))
        );
    }

    /// The identity names the library the conversions go through: here
    /// (no D3DMetal loaded) the standalone one, by its path, size and time.
    #[test]
    fn the_converter_identity_is_the_loaded_library() {
        let Some(path) = crate::msc::library_path() else {
            eprintln!("Metal Shader Converter not installed: not checked");
            return;
        };
        assert!(path.ends_with("libmetalirconverter.dylib"), "{path}");
        let id = converter();
        assert!(id.starts_with(path.as_bytes()));
        assert_eq!(id.len(), path.len() + 8 + 16);
    }

    #[test]
    fn a_stored_entry_is_read_instead_of_converting() {
        let dir = std::env::temp_dir().join(format!("victory-metal-cache-{}", std::process::id()));
        let path = dir.join("ab").join("abcd.msc");
        let made = Ok(converted(Some(vec![7; 10])));
        store(&path, &encode(&made)).unwrap();
        let read = decode(&std::fs::read(&path).unwrap()).unwrap();
        assert!(same(&read, &made));
        // No temporary file is left beside it.
        let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["abcd.msc"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
