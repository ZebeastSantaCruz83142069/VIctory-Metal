//! The title profile: what the layer knows of one build of the title's
//! code, kept in a TOML file of the user's outside the repository.
//!
//! The layer's hooks need offsets in the title's executable: functions to
//! detour or replace (with their first instructions, compared before
//! anything is written), functions the layer's code calls, globals it reads,
//! and bytes to patch. None of that is part of VIctory. A user who wants the
//! hooks writes it into a profile from their own copy of the title, and the
//! layer reads it here before the image is mapped. Without one, or for a
//! section it does not have, each patch takes its built-in table
//! (docs/asset-policy.md).
//!
//! Where the profile is found, the first that applies:
//! 1. `VICTORY_TITLE_PROFILE=<file>` (`0`, `off`, `false` or `none`: no profile);
//! 2. `title_profile` under `[paths]` in `victory.toml`;
//! 3. the file in `<data_dir>/profiles/` whose `[image] blake3` is the
//!    executable's.
//!
//! The file is read only from outside the source tree
//! ([`crate::ensure_outside_repo`]).
//!
//! What it holds:
//!
//! ```toml
//! format = 1
//! title = "free text"
//!
//! [image]
//! blake3 = "<BLAKE3 of the executable, 64 hex digits>"
//! size_of_image = 0x1000000            # optional
//! # unverified = true                  # load it without a blake3 (said)
//!
//! [functions]                          # by name; entry: its first whole instructions
//! some_function = { rva = 0x1000, entry = [0x48, 0x83, 0xEC, 0x28, 0xC3] }
//! some_callee = { rva = 0x2000 }       # one the layer calls: no entry needed
//!
//! [globals]                            # by name, offsets in the image
//! some_global = 0x3000
//!
//! [patches.some_switch]                # code patches, applied together or not at all
//! sites = [ { rva = 0x1010, old = [0x74, 0x04], new = [0x66, 0x90] } ]
//!
//! [pager]                              # any other table: a subsystem's own section
//! ```
//!
//! Before a profile is used it is checked as a whole, and any problem
//! refuses all of it (the patches then take their built-in tables):
//! - the `format`, and no unknown key (a typo is an error, not ignored);
//! - its `blake3` against the executable's: it names every address the
//!   layer will use, including functions and globals no byte comparison
//!   covers, so it must be this build's. Only `unverified = true` lets a
//!   profile without one load;
//! - every function and code patch inside an executable section of the
//!   image, every global inside one that is not, entries of five bytes or
//!   more (a detour's jump) and RIP-relative offsets inside them, a patch's
//!   old and new bytes of one length.
//!
//! The bytes are compared with the image again by each subsystem, before it
//! writes, as before: this checks the file, not the mapped code.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use serde::de::DeserializeOwned;

/// The switch that names the file, or turns profiles off.
pub const SWITCH: &str = "VICTORY_TITLE_PROFILE";
/// The format this layer reads.
pub const FORMAT: u32 = 1;
/// The folder under the data directory searched by the executable's hash.
pub const DIR: &str = "profiles";
/// The subsystems' sections the layer knows; any other table is said
/// (likely a typo), not refused.
pub const SECTIONS: &[&str] = &[
    "bvh",
    "descriptor_sites",
    "map_budget",
    "mips",
    "pager",
    "probe_guard",
    "resolution",
    "shaders",
    "stream_budget",
    "subrender",
    "time_step",
];
/// The fewest bytes of a function's entry: a detour writes a five-byte jump.
const ENTRY_MIN: usize = 5;
/// `IMAGE_SCN_MEM_EXECUTE`.
pub const SECTION_EXECUTE: u32 = 0x2000_0000;

/// How the profile names the executable.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageId {
    /// BLAKE3 of the executable's file, in hex.
    pub blake3: Option<String>,
    /// `SizeOfImage`, compared when given.
    pub size_of_image: Option<u32>,
    /// Load the profile without a `blake3`.
    #[serde(default)]
    pub unverified: bool,
    /// The archive the title needs during startup, relative to its
    /// executable.
    pub startup_archive: Option<String>,
}

/// A function of the title's.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Function {
    /// Its offset in the image.
    pub rva: u32,
    /// Its first whole instructions, five bytes or more, for a function
    /// that is detoured or replaced; empty for one that is only called.
    #[serde(default)]
    pub entry: Vec<u8>,
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    #[serde(default)]
    pub rip_relative: Vec<usize>,
}

/// Bytes of the title's code to replace where the old bytes are found.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchSite {
    pub rva: u32,
    pub old: Vec<u8>,
    pub new: Vec<u8>,
}

/// Code patches under one name: all sites are compared before any is
/// written, and all are written or none.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patches {
    pub sites: Vec<PatchSite>,
}

/// The file as written.
#[derive(Debug, Deserialize)]
struct File {
    format: u32,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    image: ImageId,
    #[serde(default)]
    functions: BTreeMap<String, Function>,
    #[serde(default)]
    globals: BTreeMap<String, u32>,
    #[serde(default)]
    patches: BTreeMap<String, Patches>,
    /// Everything else: each must be a table, a subsystem's section.
    #[serde(flatten)]
    rest: BTreeMap<String, toml::Value>,
}

/// A profile that was read, and checked against the executable.
#[derive(Debug, Clone)]
pub struct Profile {
    /// The file it came from.
    pub path: PathBuf,
    pub title: Option<String>,
    pub image: ImageId,
    functions: BTreeMap<String, Function>,
    globals: BTreeMap<String, u32>,
    patches: BTreeMap<String, Patches>,
    sections: BTreeMap<String, toml::Table>,
}

impl Profile {
    /// Reads a profile from TOML text. Checks the format and the shape
    /// only; [`Profile::check`] checks it against an executable.
    pub fn parse(text: &str, path: &Path) -> Result<Self, String> {
        let file: File = toml::from_str(text).map_err(|e| e.message().trim().to_owned())?;
        if file.format != FORMAT {
            return Err(format!(
                "format {} (this layer reads {FORMAT})",
                file.format
            ));
        }
        let mut sections = BTreeMap::new();
        for (key, value) in file.rest {
            match value {
                toml::Value::Table(table) => {
                    sections.insert(key, table);
                }
                _ => return Err(format!("`{key}` is not a key of a profile")),
            }
        }
        Ok(Profile {
            path: path.to_path_buf(),
            title: file.title,
            image: file.image,
            functions: file.functions,
            globals: file.globals,
            patches: file.patches,
            sections,
        })
    }

    /// The function named `name`.
    pub fn function(&self, name: &str) -> Option<&Function> {
        self.functions.get(name)
    }

    /// The offset of the global named `name`.
    pub fn global(&self, name: &str) -> Option<u32> {
        self.globals.get(name).copied()
    }

    /// The code patches named `name`.
    pub fn patches(&self, name: &str) -> Option<&Patches> {
        self.patches.get(name)
    }

    /// A subsystem's section, read as `T`: `None` when the profile has
    /// none, else what reading it gave.
    pub fn section<T: DeserializeOwned>(&self, name: &str) -> Option<Result<T, String>> {
        let table = self.sections.get(name)?;
        Some(
            toml::Value::Table(table.clone())
                .try_into()
                .map_err(|e: toml::de::Error| format!("[{name}]: {}", e.message().trim())),
        )
    }

    /// The names of the sections it has, in order.
    pub fn section_names(&self) -> impl Iterator<Item = &str> {
        self.sections.keys().map(String::as_str)
    }

    /// Its sections the layer does not know (likely misspelt).
    pub fn unknown_sections(&self) -> Vec<&str> {
        self.section_names()
            .filter(|name| !SECTIONS.contains(name))
            .collect()
    }

    /// Whether its `blake3` names the executable whose hash is `hash`.
    pub fn names(&self, hash: &str) -> bool {
        self.image
            .blake3
            .as_deref()
            .is_some_and(|own| own.trim().eq_ignore_ascii_case(hash.trim()))
    }

    /// Checks the profile against the executable (its BLAKE3 in hex and its
    /// sections). Every problem found, or nothing.
    pub fn check(&self, hash: &str, layout: &ImageLayout) -> Result<(), Vec<String>> {
        let mut problems = Vec::new();
        match self.image.blake3.as_deref().map(str::trim) {
            Some(own) if own.len() != 64 || !own.bytes().all(|b| b.is_ascii_hexdigit()) => {
                problems.push("[image] blake3 is not 64 hex digits".to_owned());
            }
            Some(_) if !self.names(hash) => {
                problems.push(
                    "[image] blake3 is not the executable's: the profile is for another build"
                        .to_owned(),
                );
            }
            Some(_) => {}
            None if self.image.unverified => {}
            None => problems.push(
                "[image] has no blake3: without it nothing shows the addresses are this build's \
                 (unverified = true loads it anyway)"
                    .to_owned(),
            ),
        }
        if let Some(size) = self.image.size_of_image
            && size != layout.size_of_image
        {
            problems.push(format!(
                "[image] size_of_image {size:#x} is not the executable's {:#x}",
                layout.size_of_image
            ));
        }
        for (name, f) in &self.functions {
            if !f.entry.is_empty() && f.entry.len() < ENTRY_MIN {
                problems.push(format!(
                    "function {name}: an entry of {} bytes (a detour needs {ENTRY_MIN})",
                    f.entry.len()
                ));
            }
            if let Some(&at) = f.rip_relative.iter().find(|&&at| at + 4 > f.entry.len()) {
                problems.push(format!(
                    "function {name}: rip_relative {at} is not inside its entry"
                ));
            }
            let len = f.entry.len().max(1);
            if !layout.holds(f.rva, len, true) {
                problems.push(format!(
                    "function {name} at {:#x}: not inside an executable section",
                    f.rva
                ));
            }
        }
        for (name, &rva) in &self.globals {
            if !layout.holds(rva, 1, false) {
                problems.push(format!(
                    "global {name} at {rva:#x}: not inside a section that is not executable"
                ));
            }
        }
        for (name, group) in &self.patches {
            if group.sites.is_empty() {
                problems.push(format!("patches {name}: no site"));
            }
            for site in &group.sites {
                if site.old.is_empty() || site.old.len() != site.new.len() {
                    problems.push(format!(
                        "patches {name} at {:#x}: {} old bytes and {} new",
                        site.rva,
                        site.old.len(),
                        site.new.len()
                    ));
                } else if !layout.holds(site.rva, site.old.len(), true) {
                    problems.push(format!(
                        "patches {name} at {:#x}: not inside an executable section",
                        site.rva
                    ));
                }
            }
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems)
        }
    }
}

/// What a profile is checked against: the executable's image.
#[derive(Debug, Clone, Default)]
pub struct ImageLayout {
    pub size_of_image: u32,
    pub sections: Vec<SectionSpan>,
}

/// A section of the image: its offset, its size in memory, and whether its
/// code runs.
#[derive(Debug, Clone, Copy)]
pub struct SectionSpan {
    pub rva: u32,
    pub size: u32,
    pub executable: bool,
}

impl ImageLayout {
    /// Whether `len` bytes at `rva` lie in one section that is executable
    /// or not, as asked.
    fn holds(&self, rva: u32, len: usize, executable: bool) -> bool {
        let (start, end) = (u64::from(rva), u64::from(rva) + len as u64);
        end <= u64::from(self.size_of_image)
            && self.sections.iter().any(|s| {
                s.executable == executable
                    && start >= u64::from(s.rva)
                    && end <= u64::from(s.rva) + u64::from(s.size)
            })
    }
}

/// Where the profile is to come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// Turned off (`VICTORY_TITLE_PROFILE=0`).
    Off,
    /// This file.
    File(PathBuf),
    /// The file in this folder that names the executable.
    Search(PathBuf),
}

/// Where to look: the switch's value, else the config's path, else the
/// data directory's folder.
pub fn source(switch: Option<OsString>, configured: Option<&Path>, data_dir: &Path) -> Source {
    match switch.filter(|v| !v.is_empty()) {
        Some(v)
            if matches!(
                v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "none"
            ) =>
        {
            Source::Off
        }
        Some(v) => Source::File(PathBuf::from(v)),
        None => match configured {
            Some(path) => Source::File(path.to_path_buf()),
            None => Source::Search(data_dir.join(DIR)),
        },
    }
}

/// What came of looking for a profile.
#[derive(Debug)]
pub enum Outcome {
    /// Turned off.
    Off,
    /// None was found: where it was looked for.
    Missing(String),
    /// One was found and not used: the file, and why.
    Refused(PathBuf, Vec<String>),
    /// One is used.
    Loaded(Profile),
}

/// Finds the profile for the executable whose BLAKE3 is `hash` and checks
/// it. Never fails the run: a profile that cannot be used is an outcome.
pub fn find(source: &Source, hash: &str, layout: &ImageLayout) -> Outcome {
    match source {
        Source::Off => Outcome::Off,
        Source::File(path) => match read(path) {
            Ok(profile) => checked(profile, hash, layout),
            Err(why) => Outcome::Refused(path.clone(), vec![why]),
        },
        Source::Search(dir) => {
            if let Err(e) = crate::ensure_outside_repo(dir) {
                return Outcome::Refused(dir.clone(), vec![e.to_string()]);
            }
            let Ok(entries) = std::fs::read_dir(dir) else {
                return Outcome::Missing(format!(
                    "{} does not exist ({SWITCH} names a file)",
                    dir.display()
                ));
            };
            let mut files: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "toml") && p.is_file())
                .collect();
            files.sort();
            // A file that cannot be read cannot name the executable: it is
            // passed over here, and said only if it was named.
            let found = files
                .into_iter()
                .filter_map(|p| read(&p).ok())
                .find(|p| p.names(hash));
            match found {
                Some(profile) => checked(profile, hash, layout),
                None => {
                    Outcome::Missing(format!("none in {} names this executable", dir.display()))
                }
            }
        }
    }
}

/// Reads and parses the profile at `path`, outside the source tree. Not
/// checked against an executable ([`find`] is): for its parts that name no
/// offset, such as `[shaders]` to a command that has no executable.
pub fn read(path: &Path) -> Result<Profile, String> {
    crate::ensure_outside_repo(path).map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read it: {e}"))?;
    Profile::parse(&text, path)
}

fn checked(profile: Profile, hash: &str, layout: &ImageLayout) -> Outcome {
    match profile.check(hash, layout) {
        Ok(()) => Outcome::Loaded(profile),
        Err(problems) => Outcome::Refused(profile.path, problems),
    }
}

static PROFILE: OnceLock<Profile> = OnceLock::new();

/// Makes `profile` the one [`get`] gives for the rest of the run. Once:
/// a later call is ignored and gives the first.
pub fn install(profile: Profile) -> &'static Profile {
    PROFILE.get_or_init(|| profile)
}

/// The profile in use, if one was found and checked.
pub fn get() -> Option<&'static Profile> {
    PROFILE.get()
}

impl fmt::Display for Outcome {
    /// One line for the start-up summary.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Outcome::Off => write!(f, "none ({SWITCH}=0): the patches take their built-in tables"),
            Outcome::Missing(where_) => write!(f, "none: {where_}; the patches take their built-in tables"),
            Outcome::Refused(path, problems) => write!(
                f,
                "{} not used: {}; the patches take their built-in tables",
                path.display(),
                problems.join("; ")
            ),
            Outcome::Loaded(p) => {
                write!(f, "{}", p.path.display())?;
                if let Some(title) = &p.title {
                    write!(f, " ({title})")?;
                }
                let checked = if p.image.blake3.is_some() {
                    "blake3 matches"
                } else {
                    "UNVERIFIED: no blake3"
                };
                write!(
                    f,
                    ", {checked}: {} functions, {} globals, {} patches",
                    p.functions.len(),
                    p.globals.len(),
                    p.patches.len()
                )?;
                let names: Vec<&str> = p.section_names().collect();
                if !names.is_empty() {
                    write!(f, ", sections {}", names.join(", "))?;
                }
                let unknown = p.unknown_sections();
                if !unknown.is_empty() {
                    write!(f, " (not known to this layer: {})", unknown.join(", "))?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic values only: the hashes are made here, the offsets invented.
    fn hash(byte: &str) -> String {
        byte.repeat(32)
    }

    fn layout() -> ImageLayout {
        ImageLayout {
            size_of_image: 0x10000,
            sections: vec![
                SectionSpan {
                    rva: 0x1000,
                    size: 0x4000,
                    executable: true,
                },
                SectionSpan {
                    rva: 0x5000,
                    size: 0x2000,
                    executable: false,
                },
            ],
        }
    }

    fn text(hash: &str) -> String {
        format!(
            r#"
format = 1
title = "test"

[image]
blake3 = "{hash}"
size_of_image = 0x10000

[functions]
detoured = {{ rva = 0x1000, entry = [0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 1, 2, 3, 4], rip_relative = [7] }}
called = {{ rva = 0x2000 }}

[globals]
counter = 0x5010

[patches.switch]
sites = [ {{ rva = 0x1100, old = [0x74, 0x04], new = [0x66, 0x90] }} ]

[pager]
size = 0x860
"#
        )
    }

    fn parse(text: &str) -> Result<Profile, String> {
        Profile::parse(text, Path::new("profile.toml"))
    }

    #[test]
    fn a_profile_is_read_and_checked() {
        let profile = parse(&text(&hash("ab"))).unwrap();
        assert_eq!(profile.check(&hash("AB"), &layout()), Ok(()));
        assert_eq!(profile.function("detoured").unwrap().rip_relative, vec![7]);
        assert_eq!(profile.function("called").unwrap().entry, Vec::<u8>::new());
        assert_eq!(profile.global("counter"), Some(0x5010));
        assert_eq!(
            profile.patches("switch").unwrap().sites[0].new,
            vec![0x66, 0x90]
        );
        assert!(profile.unknown_sections().is_empty());

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Pager {
            size: u32,
        }
        let pager: Pager = profile.section("pager").unwrap().unwrap();
        assert_eq!(pager.size, 0x860);
        assert!(profile.section::<Pager>("mips").is_none());
    }

    #[test]
    fn another_builds_profile_is_refused() {
        let profile = parse(&text(&hash("ab"))).unwrap();
        let problems = profile.check(&hash("cd"), &layout()).unwrap_err();
        assert!(problems[0].contains("another build"), "{problems:?}");
    }

    #[test]
    fn a_profile_without_a_hash_needs_unverified() {
        let without = text(&hash("ab")).replace(&format!("blake3 = \"{}\"", hash("ab")), "");
        let profile = parse(&without).unwrap();
        assert!(profile.check(&hash("ab"), &layout()).is_err());
        let unverified = without.replace("[image]", "[image]\nunverified = true");
        assert_eq!(
            parse(&unverified).unwrap().check(&hash("ab"), &layout()),
            Ok(())
        );
        let short = text("ab");
        assert!(
            parse(&short).unwrap().check("ab", &layout()).is_err(),
            "a blake3 of two digits"
        );
    }

    #[test]
    fn the_shape_is_strict() {
        assert!(parse(&text(&hash("ab")).replace("format = 1", "format = 2")).is_err());
        assert!(parse(&text(&hash("ab")).replace("size_of_image", "size_of_imag")).is_err());
        assert!(parse(&format!("fromat = 1\n{}", text(&hash("ab")))).is_err());
        assert!(
            parse(&text(&hash("ab")).replace("rva = 0x2000", "rva = 0x2000, extra = 1")).is_err()
        );
        let misspelt = parse(&text(&hash("ab")).replace("[pager]", "[pagr]")).unwrap();
        assert_eq!(misspelt.unknown_sections(), vec!["pagr"]);
    }

    #[test]
    fn addresses_are_checked_against_the_sections() {
        let check = |from: &str, to: &str| {
            parse(&text(&hash("ab")).replace(from, to))
                .unwrap()
                .check(&hash("ab"), &layout())
        };
        // A function in the data section, a global in the code.
        assert!(check("rva = 0x2000 }", "rva = 0x5000 }").is_err());
        assert!(check("counter = 0x5010", "counter = 0x1010").is_err());
        // Outside the image, and across the end of a section.
        assert!(check("counter = 0x5010", "counter = 0x20000").is_err());
        assert!(check("rva = 0x1100", "rva = 0x4FFF").is_err());
        // An entry too short for a jump, a displacement past its end.
        assert!(
            check(
                "entry = [0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 1, 2, 3, 4]",
                "entry = [0x48, 0x83]"
            )
            .is_err()
        );
        assert!(check("rip_relative = [7]", "rip_relative = [8]").is_err());
        // A patch whose old and new bytes differ in length.
        assert!(check("new = [0x66, 0x90]", "new = [0x90]").is_err());
        // The image's size.
        assert!(check("size_of_image = 0x10000", "size_of_image = 0x20000").is_err());
    }

    #[test]
    fn the_source_is_the_switch_then_the_config_then_the_folder() {
        let data = Path::new("data");
        let configured = Path::new("mine.toml");
        for off in ["0", "off", "OFF", "false", "none"] {
            assert_eq!(
                source(Some(off.into()), Some(configured), data),
                Source::Off
            );
        }
        assert_eq!(
            source(Some("named.toml".into()), Some(configured), data),
            Source::File("named.toml".into())
        );
        assert_eq!(
            source(Some("".into()), Some(configured), data),
            Source::File(configured.into())
        );
        assert_eq!(source(None, None, data), Source::Search(data.join(DIR)));
    }

    #[test]
    fn the_folder_gives_the_profile_that_names_the_executable() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.toml"), text(&hash("cd"))).unwrap();
        std::fs::write(dir.path().join("b.toml"), text(&hash("ab"))).unwrap();
        std::fs::write(dir.path().join("c.toml"), "not a profile").unwrap();
        let search = Source::Search(dir.path().to_path_buf());
        match find(&search, &hash("ab"), &layout()) {
            Outcome::Loaded(p) => assert_eq!(p.path, dir.path().join("b.toml")),
            other => panic!("{other}"),
        }
        assert!(matches!(
            find(&search, &hash("ef"), &layout()),
            Outcome::Missing(_)
        ));
        let absent = Source::Search(dir.path().join("absent"));
        assert!(matches!(
            find(&absent, &hash("ab"), &layout()),
            Outcome::Missing(_)
        ));
    }

    #[test]
    fn a_named_file_that_cannot_be_used_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.toml");
        std::fs::write(&path, text(&hash("cd"))).unwrap();
        assert!(matches!(
            find(&Source::File(path.clone()), &hash("ab"), &layout()),
            Outcome::Refused(..)
        ));
        assert!(matches!(
            find(
                &Source::File(dir.path().join("absent.toml")),
                &hash("ab"),
                &layout()
            ),
            Outcome::Refused(..)
        ));
        assert!(matches!(
            find(&Source::Off, &hash("ab"), &layout()),
            Outcome::Off
        ));
    }

    #[test]
    fn a_profile_inside_the_repository_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("profile.toml");
        match find(&Source::File(inside), &hash("ab"), &layout()) {
            Outcome::Refused(_, why) => assert!(why[0].contains("source tree"), "{why:?}"),
            other => panic!("{other}"),
        }
    }
}
