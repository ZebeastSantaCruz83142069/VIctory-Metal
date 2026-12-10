//! `VICTORY_SHADER_SOURCE_HASH`: what the translator is built from (this
//! crate's sources, manifest and build script, the workspace's lock file
//! and the compiler's version), for caches of translations
//! (`victory_shader::SOURCE_HASH`).

use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let mut files = vec![
        dir.join("Cargo.toml"),
        dir.join("build.rs"),
        dir.join("../../Cargo.lock"),
    ];
    sources(&dir.join("src"), &mut files);
    files.sort();
    // SipHash with fixed keys: stable for one compiler, whose version is
    // hashed too.
    let mut h = DefaultHasher::new();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc).arg("-vV").output();
    h.write(&version.map(|o| o.stdout).unwrap_or_default());
    for f in &files {
        let name = f
            .strip_prefix(&dir)
            .unwrap_or(f)
            .to_string_lossy()
            .replace('\\', "/");
        h.write(name.as_bytes());
        h.write(&std::fs::read(f).unwrap_or_default());
    }
    for watched in ["src", "Cargo.toml", "build.rs", "../../Cargo.lock"] {
        println!("cargo:rerun-if-changed={watched}");
    }
    // `VICTORY_SHADER_HASH_PIN=<16 hex digits>`: that hash instead, for a
    // build whose translations are the same as the ones a cache holds while
    // its hashed sources differ: a change that only adds a translation mode
    // of its own, which the shader cache keys on separately (as
    // `Options::native_f16`). A pin over a changed default translation keeps
    // stale translations: only for that case. It saves the cold start (every
    // program translated again, about 2 fps for minutes) per build while such
    // modes are measured.
    println!("cargo:rerun-if-env-changed=VICTORY_SHADER_HASH_PIN");
    let pin = std::env::var("VICTORY_SHADER_HASH_PIN").ok().filter(|p| {
        p.len() == 16 && p.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    });
    match pin {
        Some(pin) => {
            println!("cargo:warning=VICTORY_SHADER_HASH_PIN: translator hash pinned to {pin}");
            println!("cargo:rustc-env=VICTORY_SHADER_SOURCE_HASH={pin}");
        }
        None => println!(
            "cargo:rustc-env=VICTORY_SHADER_SOURCE_HASH={:016x}",
            h.finish()
        ),
    }
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else {
            out.push(path);
        }
    }
}
