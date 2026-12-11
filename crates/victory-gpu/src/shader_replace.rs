//! Our own compiled shaders in place of the translator's output, chosen by
//! The title program's hash (the binding contract: `shaders/replace/README.md`).
//! For the Metal
//! path: `VICTORY_SHADER_REPLACE=<hash>[,<hash>...]` names the programs that
//! take their replacement. Unset (or `0`, `off`, `none`), nothing is read and
//! every shader is the translation's. Only the programs named are replaced,
//! not every program the folder has a file for, until each has been looked at.
//!
//! The folder ([`folder`]) is `VICTORY_SHADER_REPLACE_DIR=<folder>` when that
//! is set, else the first that exists of `shader-replace` in the
//! executable's folder (a distribution's layout), then the build tree's
//! `target\shader-replace`, where the build compiles the replacements
//! (`apps/victory/build.rs`; [`candidates`] lists them). With the switch set
//! and no folder found, that is said once and nothing is replaced.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement; a named
//! program's translation is kept under a key of its own,
//! [`cache_key`]) and its [`HostShader`] is kept, its `dxil` swapped for
//! the file's bytes. So a replacement binds a subset of what the
//! translation binds, with what [`replacement_interface`] adds; that is checked
//! against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at the first use; every file is
//! checked then and a file that is not a usable container is refused with
//! one line. A refused file, or a replacement whose bindings the host does
//! not declare, leaves the translation in place.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]). They are read and
//! checked. Under `VICTORY_METAL_RT=1` each is bound to the Metal
//! top level built at the address the title's view names
//! (`docs/metal/ray-tracing-roadmap.md`, Stage 5; `crate::metal::rt::traced`);
//! without it, [`apply`] refuses a replacement that declares any.
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]), which
//! is read and checked; making an interface from the console's layout and
//! that file is not implemented: such a program
//! is said once ([`untranslated`]).
//!
//! # What differs from the replacements' interface (Mac)
//!
//! A replacement is written against the reference translation of its
//! program, and VIctory's translator has an older form of that interface.
//! What the loader does about each difference ([`replacement_interface`]):
//!
//! * **Table lists** (`t252 space1`, [`SLOT_TABLES`]). In the reference translation a table's
//!   user-data dword is where its list of host slots starts in this buffer,
//!   times 8. Here it is the table's byte offset in the title's heap, 32
//!   bytes a descriptor, and the heap's twin is in the title's slot order:
//!   so one fixed buffer in which dword `i` holds `i` gives the replacement's look-up
//!   (`Load(((table + offset) >> 5) << 2)`) the title's slot, which is the
//!   twin's. No entry has the "placed" bit (31).
//! * **Shifts** (`t253 space1`, [`SLOT_SHIFTS`]): the bytes a host raw view
//!   starts before the console's. A twin entry is the view's own address,
//!   so the buffer is zeros.
//! * **Strides** (`t255 space1`): VIctory's own table
//!   (`victory_shader::emit::VIEW_STRIDES`), bound when the translation or
//!   the replacement declares it. Its dwords keep a typed view's gap in
//!   bits 22 to 29, which the replacement's reader takes as part of the stride
//!   (`VIEW_GAP_SHIFT`; zero unless `VICTORY_TYPED_GAP` is on).
//! * **Host-computed user-data words.** The reference translation numbers them 0x100 to 0x109
//!   (`RootType::Other`); VIctory has two words of its own at 0x106 and
//!   0x107, which in the reference translation are structure views 1 and 2. A replaced program's
//!   interface carries the reference kinds marked with [`REPLACE_TAG`], which the Metal
//!   list reads through [`host_word`]; a program whose translation has a
//!   word of VIctory's own is not replaced. The reference translation places such a word at the
//!   first free dword after the console layout's own
//!   (its `emit::lower`, `host_word`), so the layout's size is
//!   kept for a named program ([`note_layout`]) and the first thread group
//!   of a dispatch in parts ([`USER_GROUP_BASE`], always 0 here: a Metal
//!   dispatch is never split) is declared there for a compute program, as
//!   the reference translation asks for it. Whether the reference translation of that
//!   program has the word is not known here; where it has not, the dword is
//!   one the replacement does not read.
//!
//! Not implemented: counts of programs replaced and files refused (the
//! log's lines say the same here), a
//! 1,000,000-slot variant and a `heap-2097152` folder
//! (the build here makes the 2,097,152-slot variant alone, in the folder
//! itself), the `-Od` variant for one NVIDIA driver, and the digest set for
//! D3D12 (the Metal converter does not read it).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE, USER_DISPATCH_THREADS, USER_FRAME_SECONDS, UserData,
    VIEW_STRIDES,
};
use victory_shader::{Container, DxilProgram, FourCC, HwStage, RootType, ShaderKind};

/// The replacements' root SRV `t252 space1`: the table lists (module notes).
pub(crate) const SLOT_TABLES: u8 = 252;
/// The replacements' root SRV `t253 space1`: the raw views' shifts (module notes).
pub(crate) const SLOT_SHIFTS: u8 = 253;
/// The replacements' root SRVs `t<SLOT_RTAS + k> space1`, `k` below [`RTAS_VIEWS`]:
/// the host top levels a replacement traces.
pub(crate) const SLOT_RTAS: u8 = 248;
/// See [`SLOT_RTAS`].
pub(crate) const RTAS_VIEWS: u8 = 4;
/// The replacements' root UAV `u252 space1`: their ray counters.
const SLOT_RT_COUNTS: u8 = 252;
/// The replacements' root UAVs `u<SLOT_INSTANCES + k> space1` and `u254 space1`: a top
/// level's instance array and the positions' pool.
const SLOT_INSTANCES: u8 = 248;
const SLOT_POOL: u8 = 254;
/// Dwords of the table lists and of the shifts: one per slot of the view
/// heap's twin (`victory_shader::emit::HEAP_VIEWS`).
const LIST_DWORDS: usize = victory_shader::emit::HEAP_VIEWS as usize;

/// Marks a `RootType::Other` code of a replaced program's interface as one
/// of the reference host-computed kinds, `REPLACE_TAG | kind` (module notes): VIctory's
/// own kinds 0x106 and 0x107 are other things in the reference numbering.
pub(crate) const REPLACE_TAG: u32 = 0x4c41_0000;
/// The reference `USER_GROUP_BASE`: the number of the first thread group in x of
/// this part of a dispatch.
pub(crate) const USER_GROUP_BASE: u32 = REPLACE_TAG | 0x104;
/// The reference `USER_RTAS + k`: not read; names the structure view whose host
/// top level is bound at `t<SLOT_RTAS + k>`.
pub(crate) const USER_RTAS: u32 = REPLACE_TAG | 0x105;

/// Whether `t<slot> space1` is a host structure's slot.
fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

/// The value of a user-data dword of the reference kind `kind` (a code marked
/// [`REPLACE_TAG`]) for a replaced program, as the Metal list fills it; `None` for
/// a code that is not a reference kind.
pub(crate) fn host_word(kind: u32) -> Option<u32> {
    if kind & 0xffff_0000 != REPLACE_TAG {
        return None;
    }
    // The first group: no Metal dispatch runs in parts. A structure's word:
    // not read.
    if kind != USER_GROUP_BASE && kind.wrapping_sub(USER_RTAS) >= u32::from(RTAS_VIEWS) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                kind = format_args!("{:#x}", kind & 0xffff),
                "shader replacement: a replaced program's interface has a reference host word this build does not fill, it reads 0"
            );
        });
    }
    Some(0)
}

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as
/// the reference translation of a substituted walk declares it (root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to, all read only but the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A compact key for the replacement filename's 16 hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container.
    bytes: Vec<u8>,
    bindings: Vec<Binding>,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<HashMap<(ReplacementHash, &'static str), File>, String>> = OnceLock::new();

/// The console layout's user-data dwords of each named program
/// ([`note_layout`]), by the program's hash.
static LAYOUTS: Mutex<Option<HashMap<ReplacementHash, u32>>> = Mutex::new(None);

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x ([`USER_GROUP_BASE`]), which a dispatch in parts sets;
/// - `strides`: the root SRV `t255 space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (not implemented: module notes).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// The programs `VICTORY_SHADER_REPLACE` names, read once: empty when it is
/// unset or an off value. Names that are not 16 lower-case hex digits are
/// said and left out.
fn chosen() -> &'static [ReplacementHash] {
    static CHOSEN: OnceLock<Vec<ReplacementHash>> = OnceLock::new();
    CHOSEN.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_SHADER_REPLACE") else {
            return Vec::new();
        };
        let (hashes, bad) = chosen_in(&value);
        if !bad.is_empty() {
            tracing::warn!(
                ?bad,
                "VICTORY_SHADER_REPLACE: not a program's 16 lower-case hex digits, left out (the value is <hash>[,<hash>...])"
            );
        }
        if !hashes.is_empty() {
            tracing::info!(
                programs = hashes.len(),
                "VICTORY_SHADER_REPLACE: the named programs take the replacement shaders in place of their translation"
            );
        }
        hashes
    })
}

/// The hashes a `VICTORY_SHADER_REPLACE` value names, and the names in it
/// that are not hashes. An off value ([`off_value`]) names none.
fn chosen_in(value: &str) -> (Vec<ReplacementHash>, Vec<String>) {
    let mut hashes = Vec::new();
    let mut bad = Vec::new();
    if off_value(value) {
        return (hashes, bad);
    }
    for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match ReplacementHash::parse(name) {
            Some(hash) if !hashes.contains(&hash) => hashes.push(hash),
            Some(_) => {}
            None => bad.push(name.to_owned()),
        }
    }
    (hashes, bad)
}

/// Whether the switch names any program.
pub(crate) fn on() -> bool {
    !chosen().is_empty()
}

/// Whether the switch names the program with these 16 hex digits.
pub(crate) fn names(hash: &str) -> bool {
    on() && ReplacementHash::parse(hash).is_some_and(|h| chosen().contains(&h))
}

/// Whether compute program `hash` walks the console's ray-tracing structures: the folder has a
/// replacement for it that traces (a `.views` file: there is one for each of the title's
/// programs with a node test). Whatever the switch names; false without the folder.
pub(crate) fn walks(hash: &str) -> bool {
    let Some(hash) = ReplacementHash::parse(hash) else { return false };
    files().is_some_and(|f| f.get(&(hash, "compute")).is_some_and(|file| !file.views.is_empty() || file.heap))
}

fn entry(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let hash = ReplacementHash::parse(hash)?;
    if !chosen().contains(&hash) {
        return None;
    }
    files()?.get(&(hash, stage))
}

/// Whether a `VICTORY_SHADER_REPLACE` value is an off value: `0`, `off` or
/// `none`, in any case, the spaces around it left out.
fn off_value(value: &str) -> bool {
    let value = value.trim();
    value.is_empty() || ["0", "off", "none"].iter().any(|off| value.eq_ignore_ascii_case(off))
}

/// The folder a `VICTORY_SHADER_REPLACE_DIR` value names, the spaces around
/// it left out: a cmd line's `set X=<folder> && ...` keeps the one before
/// `&&`, no Windows name ends in a space, and the folder with it could not
/// be read. Spaces alone name none (the default folders are looked for, as
/// when it is unset).
fn named_folder(value: &std::ffi::OsStr) -> Option<PathBuf> {
    match value.to_str() {
        Some(text) => Some(text.trim()).filter(|t| !t.is_empty()).map(PathBuf::from),
        None => Some(PathBuf::from(value)),
    }
}

/// The usable files, read at the first use; `None` when the folder was not
/// found or read, which is said once.
fn files() -> Option<&'static HashMap<(ReplacementHash, &'static str), File>> {
    FOLDER
        .get_or_init(|| {
            let read = folder().and_then(|dir| read(&dir).map(compact));
            if let Err(why) = &read {
                tracing::warn!("shader replacements: {why}; every program runs as translated");
            }
            read
        })
        .as_ref()
        .ok()
}

/// The replacements' folder: `VICTORY_SHADER_REPLACE_DIR` when set, else
/// the first that exists of [`candidates`].
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("VICTORY_SHADER_REPLACE_DIR").as_deref().and_then(named_folder) {
        return Ok(dir);
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    first_folder(&looked).ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (VICTORY_SHADER_REPLACE_DIR=<folder> names another; \
             a build with VICTORY_HELPER_DXC set compiles them)",
            looked.join(", ")
        )
    })
}

/// Where the replacements' folder is looked for, in order, from the
/// executable's folder `at`: beside the executable (a distribution's
/// layout), then the build tree's `target\shader-replace`, which `build.rs`
/// writes: one level up from `target\<profile>\` (a plain `cargo build`)
/// and two levels up from `target\<target>\<profile>\` (a build with
/// `--target`, as the Mac's). `build.rs` writes only `target\shader-replace`,
/// so the folder one level up is tried only when it is `target`: under
/// `--target` it is `target\<target>`, and a stale `shader-replace` left
/// there must not win over the real one.
fn candidates(at: &Path) -> Vec<PathBuf> {
    let up = at.parent().filter(|d| d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("target")));
    [Some(at), up, at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace"))
        .collect()
}

/// The first of `looked` that is a folder.
fn first_folder(looked: &[PathBuf]) -> Option<PathBuf> {
    looked.iter().find(|d| d.is_dir()).cloned()
}

fn read(dir: &Path) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    // The names as this pass saw them, for the warning below (no second listing).
    let names = file_names(&paths);
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        match load(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned());
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    if let Some(why) = nothing_usable(files.len(), &names) {
        tracing::warn!(folder = %dir.display(), "shader replacements: {why}");
    }
    Ok(files)
}

fn compact(files: HashMap<(String, &'static str), File>) -> HashMap<(ReplacementHash, &'static str), File> {
    files
        .into_iter()
        .map(|((hash, stage), file)| {
            let hash = ReplacementHash::parse(&hash).expect("key() validated the replacement hash");
            ((hash, stage), file)
        })
        .collect()
}

/// The file names of `paths` (those that are not valid Unicode left out).
fn file_names(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().filter_map(|p| p.file_name()?.to_str().map(str::to_owned)).collect()
}

/// Whether `name` is an HLSL source, by its extension in any case.
fn is_hlsl(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
}

/// Why a folder that gave no usable replacement deserves a warning: every
/// named program then runs as translated. The usual cause is naming the
/// HLSL sources (`shaders\replace`) in place of the compiled folder the
/// build writes (`target\shader-replace`). `None` when something is usable.
fn nothing_usable(usable: usize, names: &[String]) -> Option<String> {
    if usable > 0 {
        return None;
    }
    let sources = names.iter().filter(|n| is_hlsl(n)).count();
    Some(if sources > 0 {
        format!(
            "no usable replacement: the folder holds {sources} HLSL sources (.hlsl), not compiled .dxil files; \
             name the compiled folder the build writes (target\\shader-replace)"
        )
    } else {
        "no usable replacement in the folder: every program runs as translated".to_owned()
    })
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| ReplacementHash::parse(hash).is_some())
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    views_in(&text)
}

/// [`views`] of a file's text.
fn views_in(text: &str) -> Result<(Vec<View>, bool), String> {
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad = |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> =
            words.into_iter().map(str::parse).collect::<Result<_, _>>().map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    interface_in(&text)
}

/// [`read_interface`] of a file's text.
fn interface_in(text: &str) -> Result<Interface, String> {
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad("not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`"));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let bindings = checked(&bytes, kind, stage)?;
    let file = File { path: path.to_owned(), bytes, bindings, views: Vec::new(), heap: false, interface: None };
    Ok(((hash, stage), file))
}

/// The bindings of a replacement's container `bytes` for a `stage` program
/// of `kind`, or why the container is refused.
fn checked(bytes: &[u8], kind: ShaderKind, stage: &str) -> Result<Vec<Binding>, String> {
    let c = Container::parse(bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    // The container's own size (the header's dword at byte 24).
    let size = bytes.get(24..28).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize);
    if size != Some(bytes.len()) {
        return Err(format!("{} bytes, its container {}", bytes.len(), size.unwrap_or(0)));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC(*b"RTS0")).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    bindings(&c)
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::layout`): user data as root constants at `b0 space0`, root
/// views at `b/t/u<root parameter> space1` (SRVs and UAVs are raw views,
/// the layer's own), immediate samplers at `s<n> space0`. A structure
/// binds only at a host structure's slot (`t<SLOT_RTAS + k>`), and nothing
/// else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs),
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// A user-data entry's kind, for the log: the reference host-computed kinds by
/// their reference numbers.
fn root_text(root: RootType) -> String {
    match root {
        RootType::Other(n) if n & 0xffff_0000 == REPLACE_TAG => format!("Other({})", n & 0xffff),
        other => format!("{other:?}"),
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{}/{}", u.index, u.slot, root_text(u.root), u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions { format!("+positions(u{},u{})", SLOT_INSTANCES + v.k, SLOT_POOL) } else { String::new() }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `host` with the structure views `views` declared as the reference translation
/// of a substituted walk declares them: root SRV `SLOT_RTAS + k`, and a
/// user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the interface already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [SLOT_INSTANCES + v.k, SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

/// For a replaced program's root SRV `t<slot> space1`, a host structure's slot: the root
/// parameter and the dword of its table at which the title's structure view stands, as the
/// replacement's `.views` file declared it ([`with_views`]). `None` for any other slot.
pub(crate) fn structure_view(host: &HostShader, slot: u8) -> Option<(u8, u32)> {
    if !is_rtas_slot(slot) {
        return None;
    }
    let root = RootType::Other(USER_RTAS + u32::from(slot - SLOT_RTAS));
    host.user_data.iter().find(|u| u.root == root).map(|u| (u.slot, u.dword))
}

/// What a replaced program's root UAV `u<slot> space1` is, where it is one of the positions'
/// (`SLOT_INSTANCES`, `SLOT_POOL` and the counters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Positions {
    /// `u248+k`: the instance array of the top level at `t248+k`, whose title view stands at
    /// this root parameter's table and dword.
    Instances(u8, u32),
    /// `u254`: the pool.
    Pool,
    /// `u252`: the ray counters.
    Counts,
}

/// [`Positions`] of root UAV `slot` of `host`; `None` for a program with no structure view
/// (only a replacement has one) and for any other slot.
pub(crate) fn positions_view(host: &HostShader, slot: u8) -> Option<Positions> {
    let traces = host.user_data.iter().any(|u| matches!(u.root, RootType::Other(kind) if kind.wrapping_sub(USER_RTAS) < u32::from(RTAS_VIEWS)));
    if !traces || !host.root_uavs.contains(&slot) {
        return None;
    }
    match slot {
        SLOT_POOL => Some(Positions::Pool),
        SLOT_RT_COUNTS => Some(Positions::Counts),
        _ => structure_view(host, slot).map(|(slot, dword)| Positions::Instances(slot, dword)),
    }
}

/// The console layout of a program holds `words` user-data dwords (the
/// most of a parameter's first dword plus its count): kept for a program
/// the switch names, whose replacement's host-computed words come after
/// them ([`replacement_interface`]). `hash`: the program's 16 hex digits.
pub(crate) fn note_layout(hash: &str, words: u32) {
    if !names(hash) {
        return;
    }
    if let Some(hash) = ReplacementHash::parse(hash) {
        LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(hash, words);
    }
}

/// The user-data dwords of a console layout: what the reference translator counts
/// (its `emit::lower`, `host_word`).
pub(crate) fn layout_words(layout: &[victory_shader::RootParam]) -> u32 {
    layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0)
}

/// The interface the reference translation of the program would have, as far as it
/// can be made from VIctory's translation `host`, for a replacement that
/// binds `bindings` (module notes, "What differs"): the table lists and
/// the shifts as root SRVs when the replacement declares them, the stride
/// table likewise, and for a compute program the first group's word at the
/// first free dword from `layout_words` on. Why not, for a translation with
/// a host word of VIctory's own.
fn replacement_interface(host: &HostShader, bindings: &[Binding], layout_words: Option<u32>) -> Result<HostShader, String> {
    let own = |u: &&UserData| {
        matches!(u.root, RootType::Other(USER_DISPATCH_THREADS) | RootType::Other(USER_FRAME_SECONDS))
    };
    if let Some(u) = host.user_data.iter().find(own) {
        return Err(format!(
            "the translation's user-data dword {} is a host word of this port's own ({:?}), which the replacements' interface \
             does not have",
            u.index, u.root
        ));
    }
    let mut with = host.clone();
    let binds = |slot: u8| {
        bindings
            .iter()
            .any(|b| b.kind == 4 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(slot)))
    };
    for slot in [SLOT_TABLES, SLOT_SHIFTS, VIEW_STRIDES] {
        if binds(slot) && !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
    }
    let group_base = RootType::Other(USER_GROUP_BASE);
    if host.stage == HwStage::Cs && !with.user_data.iter().any(|u| u.root == group_base) {
        let Some(mut index) = layout_words else {
            return Err("the console layout's user-data size is not known for it".to_owned());
        };
        while with.user_data.iter().any(|u| u.index == index) {
            index += 1;
        }
        with.user_data.push(UserData { index, slot: 0, root: group_base, dword: 0 });
        with.user_data.sort_by_key(|u| u.index);
    }
    Ok(with)
}

/// The translation `host` of program `hash` of `stage` with its
/// replacement's code and interface, if the switch names the program and
/// the folder has a usable file for it. The file's path with it.
pub fn apply(hash: &str, stage: &str, host: &HostShader) -> Option<(HostShader, &'static Path)> {
    let file = entry(hash, stage)?;
    let words = ReplacementHash::parse(hash)
        .and_then(|h| LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&h).copied()));
    match replaced(host, file, words) {
        Ok(with) => {
            tracing::info!(
                hash,
                stage,
                file = %file.path.display(),
                size = file.bytes.len(),
                blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
                structure_views = %views_text(&file.views),
                heap_structures = file.heap,
                interface = %interface(&with),
                "shader replaced"
            );
            Some((with, &file.path))
        }
        Err(why) => {
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            None
        }
    }
}

/// `host` with `file`'s code and the interface it binds through, or why
/// the file cannot take the translation's place.
fn replaced(host: &HostShader, file: &File, layout_words: Option<u32>) -> Result<HostShader, String> {
    let structures = crate::mac_switches::metal_rt();
    replaced_with(host, file, layout_words, structures, structures && crate::metal::rt::positions_on())
}

/// [`replaced`], with whether Metal structures are built (`VICTORY_METAL_RT=1`). A replacement
/// that traces is taken only then: its structure views are bound to the Metal top levels built
/// beside the console's (`crate::metal::rt::traced`, the roadmap's Stage 5). `positions`: the
/// positions' pool is on (`VICTORY_METAL_RT_POSITIONS_MB`); a view declared with positions is
/// taken only then. Not yet: structures picked from the view heap.
fn replaced_with(host: &HostShader, file: &File, layout_words: Option<u32>, structures: bool, positions: bool) -> Result<HostShader, String> {
    if !file.views.is_empty() || file.heap {
        let not = if !structures {
            Some("which are built only under VICTORY_METAL_RT=1")
        } else if file.heap {
            Some("and picks structures from the view heap, which the Metal path does not bind yet")
        } else if !positions && file.views.iter().any(|v| v.positions) {
            Some("with the positions' pool, which is made only under VICTORY_METAL_RT_POSITIONS_MB=<MiB>")
        } else {
            None
        };
        if let Some(not) = not {
            return Err(format!("it traces host ray-tracing structures ({}), {not}", views_text(&file.views)));
        }
    }
    let with = replacement_interface(host, &file.bindings, layout_words)?;
    let with = with_views(&with, &file.views)?;
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        return Err(format!(
            "it binds {b}, which the host does not declare for this program (it declares: {})",
            interface(&with)
        ));
    }
    let mut with = with;
    with.dxil = file.bytes.clone();
    Ok(with)
}

/// Program `hash` of `stage` does not translate: said if the switch names
/// it and the folder has a replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = entry(hash, stage) else {
        return;
    };
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        interface_file = file.interface.is_some(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation (an interface from the console layout and an .interface file is not made in this port)"
    );
}

/// What a named program's translation is cached under besides the
/// translator's own key (`crate::shader_cache`): that the program is named,
/// and its replacement's bytes when the folder has one. `None` for a
/// program the switch does not name: with the switch unset no key changes.
/// A replacement never enters the cache; the key keeps a named program's
/// translation apart, as its interface is what the replacement binds
/// through. `container`: the console container.
pub(crate) fn cache_key(container: &[u8]) -> Option<[u8; 32]> {
    if !on() {
        return None;
    }
    let hash = blake3::hash(container).to_hex();
    let hash = &hash[..16];
    if !names(hash) {
        return None;
    }
    let mut key = blake3::Hasher::new();
    key.update(b"shader replace");
    for (stage, _) in STAGES {
        match entry(hash, stage) {
            Some(file) => {
                key.update(stage.as_bytes());
                key.update(&(file.bytes.len() as u64).to_le_bytes());
                key.update(&file.bytes);
            }
            None => {
                key.update(b"none");
            }
        }
    }
    Some(*key.finalize().as_bytes())
}

/// Whether this bind of replaced program `hash` is the one at which the list logs the views
/// its tables hold (the "shader replacement views" line): its 64th, once, by when the heap's
/// twin has the views of its first binds. A replacement types its handles itself (a
/// `RWBuffer<float4>`, say) where the translation asks the view-stride table whether a view's
/// format is an integer one, so the line shows each view's stride dword and whether its entry
/// has a buffer and a typed view.
pub(crate) fn logs_views(hash: &str) -> bool {
    static BINDS: Mutex<Option<HashMap<ReplacementHash, u32>>> = Mutex::new(None);
    let Some(hash) = ReplacementHash::parse(hash) else {
        return false;
    };
    let mut binds = BINDS.lock().unwrap_or_else(|e| e.into_inner());
    let count = binds.get_or_insert_with(HashMap::new).entry(hash).or_insert(0);
    *count = count.saturating_add(1);
    *count == 64
}

/// The fixed buffers a replacement's `t252` and `t253` read (module notes):
/// GPU addresses of the table lists, in which dword `i` holds `i`, and of
/// the shifts, all zeros; made at the first use. `None` without the Metal
/// backend or its memory.
#[cfg(windows)]
pub(crate) fn lists() -> Option<(u64, u64)> {
    static LISTS: OnceLock<Option<(crate::metal::pages::Ours, crate::metal::pages::Ours)>> = OnceLock::new();
    LISTS
        .get_or_init(|| {
            let bytes = (LIST_DWORDS * 4).next_multiple_of(1 << 16);
            let tables = crate::metal::pages::Ours::new(bytes)?;
            let shifts = crate::metal::pages::Ours::new(bytes)?;
            for i in 0..LIST_DWORDS {
                // SAFETY: inside the table, a dword per slot.
                unsafe { tables.at.cast::<u32>().add(i).write(i as u32) };
            }
            Some((tables, shifts))
        })
        .as_ref()
        .map(|(tables, shifts)| (tables.gpu, shifts.gpu))
}

/// For the Metal tests (`crate::metal::tests`): the translation `host` of a compute program with
/// the container `bytes` in its code's place, checked and given its interface as [`apply`] does
/// with a file of the folder.
#[cfg(all(test, windows))]
pub(crate) fn replaced_for_test(host: &HostShader, bytes: &[u8], layout_words: Option<u32>) -> Result<HostShader, String> {
    let bindings = checked(bytes, ShaderKind::Compute, "compute")?;
    let file = File {
        path: PathBuf::from("test.compute.dxil"),
        bytes: bytes.to_vec(),
        bindings,
        views: Vec::new(),
        heap: false,
        interface: None,
    };
    replaced(host, &file, layout_words)
}

/// [`replaced_for_test`] for a container that traces: with the structure views `views` declares (a
/// `.views` file's text), as where Metal structures are built.
#[cfg(all(test, windows))]
pub(crate) fn replaced_with_views_for_test(host: &HostShader, bytes: &[u8], layout_words: Option<u32>, views: &str) -> Result<HostShader, String> {
    let bindings = checked(bytes, ShaderKind::Compute, "compute")?;
    let (views, heap) = views_in(views)?;
    let file = File { path: PathBuf::from("test.compute.dxil"), bytes: bytes.to_vec(), bindings, views, heap, interface: None };
    replaced_with(host, &file, layout_words, true, true)
}

/// For the Metal tests: a file of the replacements' folder as the loader reads it, with an
/// interface made from its own bindings alone (64 dwords of user data, each root view and
/// structure it binds in space 1, a plain sampler for each it binds), so that it can be given a
/// root signature and converted without its program's translation. Its stage's name with it.
#[cfg(all(test, windows))]
pub(crate) fn standalone_for_test(path: &Path) -> Result<(HostShader, &'static str), String> {
    let ((_, stage), file) = load(path)?;
    let plain = victory_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison: 0,
        border: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let mut host = HostShader {
        stage: match stage {
            "compute" => HwStage::Cs,
            "pixel" => HwStage::Ps,
            "vertex" => HwStage::Vs,
            _ => HwStage::Ms,
        },
        dxil: file.bytes.clone(),
        user_data: vec![UserData { index: 63, slot: 0, root: RootType::Constants, dword: 0 }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    };
    for b in &file.bindings {
        for register in b.lower..=b.upper.min(b.lower + 255) {
            let slot = u8::try_from(register).map_err(|_| format!("it binds {b}"))?;
            match (b.kind, b.space) {
                (2, USER_DATA_SPACE) if register == 0 => {}
                (1, SAMPLER_SPACE) => {
                    while host.static_samplers.len() <= register as usize {
                        host.static_samplers.push(plain);
                    }
                }
                (4, ROOT_CBV_SPACE) => host.root_srvs.push(slot),
                (7, ROOT_CBV_SPACE) => host.root_uavs.push(slot),
                _ => return Err(format!("it binds {b}, which no part of the replacements' interface is")),
            }
        }
    }
    Ok((host, stage))
}

#[cfg(test)]
#[test]
fn a_folder_of_sources_or_of_nothing_is_warned_about_and_a_usable_one_is_not() {
    let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    let sources = names(&["a000000000000001.compute.hlsl", "a000000000000001.compute.views"]);
    assert!(nothing_usable(0, &sources).is_some_and(|w| w.contains("1 HLSL sources") && w.contains("target\\shader-replace")));
    assert!(nothing_usable(0, &names(&[])).is_some_and(|w| w.contains("no usable replacement in the folder")));
    assert_eq!(nothing_usable(85, &sources), None);
    // Any case of the extension.
    assert!(nothing_usable(0, &names(&["002E93A6CC2AA355.COMPUTE.HLSL"])).is_some_and(|w| w.contains("1 HLSL sources")));
}

#[cfg(test)]
#[test]
fn a_folder_of_hlsl_sources_reads_as_nothing_usable_and_its_names_give_the_hint() {
    let dir = std::env::temp_dir().join(format!("victory-shader-replace-sources-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["a000000000000001.compute.hlsl", "a000000000000002.compute.HLSL", "a000000000000001.compute.views"] {
        std::fs::write(dir.join(name), b"// source, not a container").unwrap();
    }
    let files = read(&dir).expect("a readable folder");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    let warning = nothing_usable(files.len(), &file_names(&paths));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(files.is_empty());
    assert!(warning.is_some_and(|w| w.contains("2 HLSL sources") && w.contains("target\\shader-replace")));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
        let repo = Path::new("repo");
        let target = repo.join("target");
        // `cargo build --release -p victory`: target\release\victory.exe, and build.rs
        // writes target\shader-replace, one level up.
        let plain = target.join("release");
        assert_eq!(
            candidates(&plain),
            vec![plain.join("shader-replace"), target.join("shader-replace"), repo.join("shader-replace")]
        );
        // `--target x86_64-pc-windows-gnullvm` (the Mac's build): target\<target>\release\victory.exe,
        // two levels up, and not target\<target>\shader-replace, which the build never writes.
        let explicit = target.join("x86_64-pc-windows-gnullvm").join("release");
        assert_eq!(candidates(&explicit), vec![explicit.join("shader-replace"), target.join("shader-replace")]);
    }

    #[test]
    fn a_stale_target_triple_shader_replace_does_not_win_over_the_build_output() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let repo = std::env::temp_dir().join(format!("victory-shader-replace-order-{}-{unique}", std::process::id()));
        let triple = repo.join("target").join("x86_64-pc-windows-gnullvm");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(triple.join("shader-replace")).unwrap();
        std::fs::create_dir_all(triple.join("release")).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        let found = first_folder(&candidates(&triple.join("release")));
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(found, Some(built));
    }

    #[test]
    fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
        assert_eq!(std::mem::size_of::<ReplacementHash>(), std::mem::size_of::<u64>());
        let hash = ReplacementHash::parse("a000000000000003").unwrap();
        assert_eq!(hash.0, 0xa000000000000003);

        assert!(ReplacementHash::parse("191ECAED66EEA3B1").is_none());
        assert!(ReplacementHash::parse("191ecaed66eea3").is_none());
        assert!(ReplacementHash::parse("191ecaed66eea3bZ").is_none());
        let (parsed, stage, _) = key("a000000000000003.compute.dxil", ".dxil").unwrap();
        assert_eq!(ReplacementHash::parse(&parsed), Some(hash));
        assert_eq!(stage, "compute");
        assert!(key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
    }

    // Mac: the switch names programs (rather than naming a folder, or turning the replacements off).
    #[test]
    fn the_switch_names_programs_by_their_hashes_and_says_which_names_are_not() {
        let hash = |h| ReplacementHash::parse(h).unwrap();
        assert_eq!(chosen_in("a000000000000004"), (vec![hash("a000000000000004")], vec![]));
        assert_eq!(
            chosen_in(" a000000000000004, a000000000000005 ,a000000000000004,"),
            (vec![hash("a000000000000004"), hash("a000000000000005")], vec![])
        );
        assert_eq!(chosen_in("all,A1BF269D5B19F025"), (vec![], vec!["all".to_owned(), "A1BF269D5B19F025".to_owned()]));
        for off in ["", " ", "0", "off", "None"] {
            assert_eq!(chosen_in(off), (vec![], vec![]), "{off:?}");
        }
    }

    // Mac: the files' two side formats, from the shipped replacement files.
    #[test]
    fn a_views_file_declares_each_structure_view_once_at_a_descriptors_start() {
        let v = |k, slot, dword, positions| View { k, slot, dword, positions };
        assert_eq!(
            views_in("# the near and far structures\n0 1 64\n1 1 96 positions   # with positions\nheap\n"),
            Ok((vec![v(0, 1, 64, false), v(1, 1, 96, true)], true))
        );
        assert!(views_in("0 1 64\n0 1 96\n").unwrap_err().contains("declared twice"));
        assert!(views_in("4 1 64\n").unwrap_err().contains("structure view 4"));
        assert!(views_in("0 1 60\n").unwrap_err().contains("multiple of 8"));
        assert!(views_in("0 1\n").unwrap_err().contains("not three numbers"));
        assert!(views_in("# nothing\n").unwrap_err().contains("no structure view"));
    }

    #[test]
    fn an_interface_file_declares_the_group_base_the_strides_and_samplers_in_order() {
        let text = "user 7 group-base   # Other(260)\nstrides\nsampler 0 00000000 00c00000 18500000 00000000\nsampler 1 0x92 00c00000 14000000 00000000 compare\n";
        assert_eq!(
            interface_in(text),
            Ok(Interface {
                group_base: Some(7),
                strides: true,
                samplers: vec![([0, 0x00c0_0000, 0x1850_0000, 0], false), ([0x92, 0x00c0_0000, 0x1400_0000, 0], true)],
            })
        );
        assert!(interface_in("sampler 1 0 0 0 0\n").unwrap_err().contains("s0 comes next"));
        assert!(interface_in("user 7 group-base\nuser 8 group-base\n").unwrap_err().contains("twice"));
        assert!(interface_in("tables\n").unwrap_err().contains("line 1"));
    }

    fn translation(stage: HwStage, user_data: Vec<UserData>) -> HostShader {
        HostShader {
            stage,
            dxil: vec![1, 2, 3],
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        }
    }

    fn table(index: u32, slot: u8) -> UserData {
        UserData { index, slot, root: RootType::Table, dword: 0 }
    }

    fn binding(kind: u32, space: u32, register: u32) -> Binding {
        Binding { kind, space, lower: register, upper: register, structure: false }
    }

    fn file(bindings: Vec<Binding>) -> File {
        File { path: PathBuf::from("x.compute.dxil"), bytes: vec![9, 9], bindings, views: Vec::new(), heap: false, interface: None }
    }

    // Mac: the interface a replacement binds through, made from this port's translation.
    #[test]
    fn a_replaced_compute_program_gets_the_replacements_lists_and_its_first_group_after_the_layouts_words() {
        // The title's ray tile sort as this port translates it: two tables, at dwords 4 and 5.
        let host = translation(HwStage::Cs, vec![table(4, 0), table(5, 1)]);
        let f = file(vec![binding(2, USER_DATA_SPACE, 0), binding(4, ROOT_CBV_SPACE, 252), binding(4, ROOT_CBV_SPACE, 253)]);
        let with = replaced(&host, &f, Some(6)).expect("it binds what the host declares");
        assert_eq!(with.dxil, vec![9, 9]);
        assert_eq!(with.root_srvs, vec![SLOT_TABLES, SLOT_SHIFTS]);
        assert_eq!(
            with.user_data,
            vec![table(4, 0), table(5, 1), UserData { index: 6, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 }]
        );
        assert_eq!(with.user_data_dwords(), 8);
        assert!(interface(&with).contains("6:0/Other(260)/0"), "{}", interface(&with));
        // A layout with words the program does not read: the first group still comes after them.
        let with = replaced(&host, &f, Some(11)).unwrap();
        assert_eq!(with.user_data.last().map(|u| u.index), Some(11));
        assert_eq!(with.user_data_dwords(), 12);
        // Without the layout's size the word's place is not known.
        assert!(replaced(&host, &f, None).unwrap_err().contains("layout"));
        // The stride table is this port's own, bound when the replacement declares it.
        let strides = file(vec![binding(4, ROOT_CBV_SPACE, 255)]);
        assert_eq!(replaced(&host, &strides, Some(6)).unwrap().root_srvs, vec![VIEW_STRIDES]);
    }

    #[test]
    fn a_replacement_that_binds_what_the_host_does_not_declare_is_refused() {
        let host = translation(HwStage::Cs, vec![table(4, 0)]);
        // A title root view, a typed SRV by register, a sampler, a register range without end.
        for b in [binding(4, ROOT_CBV_SPACE, 3), binding(3, 0, 0), binding(1, SAMPLER_SPACE, 0), binding(7, ROOT_CBV_SPACE, 254)] {
            let why = replaced(&host, &file(vec![b]), Some(5)).unwrap_err();
            assert!(why.contains("does not declare"), "{why}");
        }
        let unbounded = Binding { kind: 4, space: ROOT_CBV_SPACE, lower: 252, upper: u32::MAX, structure: false };
        assert!(replaced(&host, &file(vec![unbounded]), Some(5)).is_err());
        // User data, of a program that has none.
        let none = translation(HwStage::Ps, Vec::new());
        assert!(replaced(&none, &file(vec![binding(2, USER_DATA_SPACE, 0)]), None).is_err());
        // A pixel program gets no first group.
        let pixel = translation(HwStage::Ps, vec![table(4, 0)]);
        assert_eq!(replaced(&pixel, &file(vec![binding(2, USER_DATA_SPACE, 0)]), None).unwrap().user_data, vec![table(4, 0)]);
    }

    #[test]
    fn this_ports_own_host_words_and_the_replacements_structure_words_do_not_meet() {
        // VIctory's 0x106 and 0x107 are the reference structure views 1 and 2: a translation with one is not replaced,
        for own in [USER_DISPATCH_THREADS, USER_FRAME_SECONDS] {
            let host = translation(HwStage::Cs, vec![UserData { index: 6, slot: 0, root: RootType::Other(own), dword: 0 }]);
            assert!(replaced(&host, &file(Vec::new()), Some(6)).unwrap_err().contains("this port's own"));
        }
        // and the reference kinds are marked, so the list fills them through `host_word` alone.
        assert_eq!(host_word(USER_DISPATCH_THREADS), None);
        assert_eq!(host_word(USER_FRAME_SECONDS), None);
        assert_eq!(host_word(USER_GROUP_BASE), Some(0));
        for k in 0..u32::from(RTAS_VIEWS) {
            assert_eq!(host_word(USER_RTAS + k), Some(0));
            assert_ne!(USER_RTAS + k, USER_DISPATCH_THREADS);
            assert_ne!(USER_RTAS + k, USER_FRAME_SECONDS);
        }
        // A structure view is declared as the reference translation declares it, at the same place or not at all.
        let host = translation(HwStage::Cs, vec![table(4, 0)]);
        let view = View { k: 1, slot: 0, dword: 64, positions: true };
        let with = with_views(&host, &[view]).unwrap();
        assert_eq!(with.user_data.last(), Some(&UserData { index: 5, slot: 0, root: RootType::Other(USER_RTAS + 1), dword: 64 }));
        assert_eq!((with.root_srvs.clone(), with.root_uavs.clone()), (vec![249], vec![249, 254, 252]));
        assert!(with_views(&with, &[View { dword: 96, ..view }]).unwrap_err().contains("structure view 1"));
        assert_eq!(structure_view(&with, 249), Some((0, 64)));
        assert_eq!(structure_view(&with, 248), None);
        assert_eq!(structure_view(&with, 252), None);
        // A replacement that traces is taken only where Metal structures are built, and not yet with the
        // positions' pool or structures from the view heap.
        let mut tracing = file(Vec::new());
        tracing.views = vec![View { positions: false, ..view }];
        assert!(replaced_with(&host, &tracing, Some(5), false, false).unwrap_err().contains("VICTORY_METAL_RT=1"));
        let taken = replaced_with(&host, &tracing, Some(5), true, false).unwrap();
        assert_eq!(structure_view(&taken, 249), Some((0, 64)));
        tracing.views = vec![view];
        assert!(replaced_with(&host, &tracing, Some(5), true, false).unwrap_err().contains("VICTORY_METAL_RT_POSITIONS_MB"));
        let with_pool = replaced_with(&host, &tracing, Some(5), true, true).unwrap();
        assert_eq!(positions_view(&with_pool, 254), Some(Positions::Pool));
        assert_eq!(positions_view(&with_pool, 252), Some(Positions::Counts));
        assert_eq!(positions_view(&with_pool, 249), Some(Positions::Instances(0, 64)));
        assert_eq!(positions_view(&with_pool, 248), None);
        assert_eq!(positions_view(&host, 254), None);
        tracing.views = vec![View { positions: false, ..view }];
        tracing.heap = true;
        assert!(replaced_with(&host, &tracing, Some(5), true, true).unwrap_err().contains("view heap"));
    }
}

#[cfg(test)]
mod env_tests {
    use super::{named_folder, off_value};
    use std::ffi::OsStr;
    use std::path::PathBuf;

    #[test]
    fn the_off_values_are_read_whatever_their_case_and_spaces() {
        for v in ["0", "off", "none", "OFF", "Off", " None ", "0 "] {
            assert!(off_value(v), "{v:?} turns the replacements off");
        }
        for v in ["1", r"D:\shaders", "offline", "a000000000000004"] {
            assert!(!off_value(v), "{v:?} is not an off value");
        }
    }

    #[test]
    fn a_named_folder_is_taken_without_the_spaces_around_it() {
        // `set VICTORY_SHADER_REPLACE_DIR=D:\x && victory ...` in cmd keeps the space
        // before `&&`; Windows names never end in a space.
        assert_eq!(named_folder(OsStr::new(r"D:\victory\shader-replace ")), Some(PathBuf::from(r"D:\victory\shader-replace")));
        assert_eq!(named_folder(OsStr::new(r"D:\victory\shader-replace")), Some(PathBuf::from(r"D:\victory\shader-replace")));
        // Only spaces: as if unset, the default folders are looked for.
        assert_eq!(named_folder(OsStr::new("  ")), None);
    }
}
